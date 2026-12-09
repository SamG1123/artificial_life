"""TaskAgent loop tests with a scripted fake LLM (no network)."""
import json
import os
from queue import Queue
from types import SimpleNamespace

import pytest

os.environ.setdefault("GROQ_API_KEY", "test-key")

from automation.task_agent import TaskAgent  # noqa: E402
from automation.tools import ToolBox, _unwrap_shell  # noqa: E402
from decision.safety import SafetyValidator, SafetyVerdict  # noqa: E402


def _call(name, args, call_id="c1"):
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def _resp(content="", calls=None):
    msg = SimpleNamespace(content=content, tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=SimpleNamespace(total_tokens=10))


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)


@pytest.fixture
def toolbox(tmp_path):
    return ToolBox(safety=SafetyValidator(store_dir=str(tmp_path)))


def make_agent(toolbox, responses, **kw):
    agent = TaskAgent(toolbox=toolbox, **kw)
    agent.client = FakeLLM(responses)
    return agent


def test_tool_then_finish(toolbox, tmp_path):
    (tmp_path / "a.txt").write_text("hi")
    agent = make_agent(toolbox, [
        _resp(calls=[_call("list_dir", {"path": str(tmp_path)})]),
        _resp(calls=[_call("finish", {"answer": "There is 1 file: a.txt", "success": True})]),
    ])
    res = agent.run("what files are there?")
    assert res.success and "a.txt" in res.answer
    assert agent.goal_completed and agent.last_answer == res.answer
    assert agent.action_history[0]["action"]["action"] == "list_dir"
    # the tool result was fed back to the model
    tool_msgs = [m for m in agent.client.requests[1]["messages"] if m["role"] == "tool"]
    assert "a.txt" in tool_msgs[0]["content"]


def test_garbled_finish_name_and_json_text_answer(toolbox):
    agent = make_agent(toolbox, [_resp(calls=[_call("name=functions.finish", {"answer": "ok!", "success": True})])])
    assert agent.run("x").answer == "ok!"

    agent = make_agent(toolbox, [_resp(content='{"answer": "from text", "success": false}')])
    res = agent.run("x")
    assert res.answer == "from text" and res.success is False


def test_empty_finish_is_sent_back(toolbox):
    agent = make_agent(toolbox, [
        _resp(calls=[_call("finish", {"answer": "", "success": True})]),
        _resp(calls=[_call("finish", {"answer": "real answer", "success": True})]),
    ])
    assert agent.run("x").answer == "real answer"


def test_declined_and_blocked_actions_do_not_run(toolbox, tmp_path):
    target = tmp_path / "keep.txt"
    target.write_text("original")
    asked = []
    agent = make_agent(toolbox, [
        _resp(calls=[_call("write_file", {"path": str(target), "content": "new"})]),
        _resp(calls=[_call("run_shell", {"command": "Remove-Item C:/x -Recurse"}, "c2")]),
        _resp(calls=[_call("finish", {"answer": "stopped", "success": False}, "c3")]),
    ], confirm=lambda reason: asked.append(reason) or False)
    res = agent.run("overwrite it")
    assert target.read_text() == "original"
    assert asked and "overwrite existing file" in asked[0]
    assert res.steps[0].result.startswith("DECLINED")
    assert res.steps[1].result.startswith("BLOCKED")


def test_max_steps(toolbox, tmp_path):
    agent = make_agent(toolbox, [_resp(calls=[_call("list_dir", {"path": str(tmp_path)}, f"c{i}")])
                                 for i in range(3)], max_steps=3)
    res = agent.run("loop forever")
    assert not res.success and "3 steps" in res.answer


@pytest.mark.parametrize("command,expected", [
    ("Get-ChildItem C:/", "allow"),
    ("git status", "allow"),
    ("(Get-CimInstance -ClassName Win32_OperatingSystem).Caption", "allow"),
    ("Get-PSDrive C | Select-Object Used,Free", "allow"),
    ("Get-Volume -DriveLetter C | Format-List", "allow"),
    ('powershell -NoProfile -Command "Get-Date"', "allow"),
    ("git push", "confirm"),
    ("del a.txt", "confirm"),
    ("python x.py", "confirm"),
    ("Get-ChildItem | Remove-Item", "confirm"),
    ("Get-ChildItem | Where-Object { rm x }", "confirm"),
    ("(Get-Item x).Delete()", "confirm"),
    ("Get-Date > out.txt", "confirm"),
    ("Remove-Item x -Recurse", "block"),
    ("format C:", "block"),
    ("shutdown /s", "block"),
])
def test_shell_safety(toolbox, command, expected):
    assert toolbox.check("run_shell", {"command": command})[0].value == expected


def test_write_new_file_allowed_overwrite_confirmed(toolbox, tmp_path):
    assert toolbox.check("write_file", {"path": str(tmp_path / "new.txt"), "content": "x"})[0] == SafetyVerdict.ALLOW
    (tmp_path / "old.txt").write_text("x")
    assert toolbox.check("write_file", {"path": str(tmp_path / "old.txt"), "content": "y"})[0] == SafetyVerdict.CONFIRM


def test_dangerous_hotkey_blocked(toolbox):
    assert toolbox.check("press_keys", {"keys": ["win", "l"], "window": "any"})[0] == SafetyVerdict.BLOCK


def test_unwrap_shell():
    assert _unwrap_shell('powershell -NoProfile -Command "Get-Date"') == "Get-Date"
    assert _unwrap_shell("Get-Date") == "Get-Date"


def test_brain_ask_confirmation_reads_reply_from_queue():
    from brain import CognitiveBrain

    said = []
    fake = SimpleNamespace(goal_queue=Queue(), _say=said.append,
                           memory=SimpleNamespace(add_event=lambda *a: None))
    fake.goal_queue.put("yes please")
    assert CognitiveBrain.ask_confirmation(fake, "delete temp files", timeout=2) is True
    fake.goal_queue.put("no")
    assert CognitiveBrain.ask_confirmation(fake, "delete temp files", timeout=2) is False
    assert CognitiveBrain.ask_confirmation(fake, "delete temp files", timeout=1.5) is False  # no reply


def test_rate_limit_switches_to_fallback_model(toolbox):
    agent = make_agent(toolbox, [])
    calls = []

    def create(**kwargs):
        calls.append(kwargs["model"])
        if len(calls) == 1:
            raise RuntimeError("Error code: 429 - Rate limit reached. Please try again in 5s")
        return _resp(calls=[_call("finish", {"answer": "done via fallback", "success": True})])

    agent.client.chat.completions.create = create
    res = agent.run("x")
    assert res.answer == "done via fallback"
    assert calls == [agent.default_model, agent.fallback_model]
    assert agent.model == agent.fallback_model  # reset at the start of the next task
