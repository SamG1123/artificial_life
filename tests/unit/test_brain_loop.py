"""Brain, scheduler and helper behaviour that used to fail silently (no network)."""
import os
import threading
import time
from queue import Queue
from types import SimpleNamespace

import pytest

os.environ.setdefault("GROQ_API_KEY", "test-key")

import llm  # noqa: E402
from brain import CognitiveBrain, CognitiveState  # noqa: E402
from reasoning.planner import TaskScheduler  # noqa: E402


class Memory:
    def __init__(self):
        self.events = []

    def add_event(self, kind, text):
        self.events.append((kind, text))

    def log_episode(self, *a):
        pass

    def recall_context(self, goal, limit=3, context=None):
        return f"- last time: {goal} worked with the shell"


class Executor:
    accepts_context = True

    def __init__(self):
        self.calls, self.goal_completed, self.action_history = [], True, []
        self.running = self.most_at_once = 0

    def execute_goal(self, goal, context=""):
        self.running += 1
        self.most_at_once = max(self.most_at_once, self.running)
        time.sleep(0.1)
        self.calls.append((goal, context))
        self.running -= 1


@pytest.fixture
def brain(monkeypatch):
    b = CognitiveBrain(executor=Executor(), memory=Memory(), tts_queue=Queue(), goal_queue=Queue())
    monkeypatch.setattr(b, "_reflect_on_outcome", lambda *a: None)
    b.said = []
    monkeypatch.setattr(b, "_say", b.said.append)
    return b


# ── scheduler ────────────────────────────────────────────────────

def test_due_goals_are_taken_one_at_a_time_and_none_are_lost(tmp_path):
    from reasoning import ReasoningEngine
    engine = ReasoningEngine(store_dir=str(tmp_path))
    past = time.time() - 5
    for i, goal in enumerate("ABC"):
        engine.schedule_goal(goal, past + i)
    assert engine.dequeue_due_scheduled_goal()["goal"] == "A"
    # the others are still on disk, so a restart keeps them too
    assert [t.goal for t in TaskScheduler(tmp_path / "scheduled_tasks.json").list_tasks()] == ["B", "C"]
    assert [engine.dequeue_due_scheduled_goal()["goal"] for _ in range(2)] == ["B", "C"]
    assert engine.dequeue_due_scheduled_goal() is None


def test_cancelling_a_scheduled_goal_does_not_hang(tmp_path):
    sched = TaskScheduler(tmp_path / "t.json")
    task = sched.schedule("A", time.time() + 60)
    done = []
    t = threading.Thread(target=lambda: done.append(sched.cancel(task.id)), daemon=True)
    t.start()
    t.join(3)
    assert done == [True] and sched.list_tasks() == []


# ── goals ────────────────────────────────────────────────────────

def test_memory_reaches_the_executor(brain):
    brain._execute_goal("back up photos")
    goal, context = brain.executor.calls[0]
    assert goal == "back up photos" and "worked with the shell" in context


def test_user_and_scheduled_goals_do_not_overlap(brain):
    t = threading.Thread(target=brain._run_scheduled_goal, args=("scheduled",))
    t.start()
    while not brain.executor.running:
        time.sleep(0.005)
    brain._execute_goal("from user")
    t.join()
    assert [g for g, _ in brain.executor.calls] == ["scheduled", "from user"]
    assert brain.executor.most_at_once == 1


# ── permission questions ─────────────────────────────────────────

def _ask(brain, reply):
    threading.Timer(0.2, brain.goal_queue.put, [reply]).start()
    return brain.ask_confirmation("delete x", timeout=3)


def test_an_earlier_yes_does_not_approve(brain):
    brain.goal_queue.put("ok")
    assert brain.ask_confirmation("delete x", timeout=0.3) is False
    assert brain.goal_queue.get_nowait() == "ok"          # still handled as normal input
    assert _ask(brain, "yes please") is True
    assert _ask(brain, "don\u2019t") is False


def test_a_request_instead_of_an_answer_is_kept(brain):
    assert _ask(brain, "what time is it?") is False
    assert brain.goal_queue.get_nowait() == "what time is it?"


def test_main_loop_leaves_the_reply_for_the_question(brain):
    result = []
    t = threading.Thread(target=lambda: result.append(brain.ask_confirmation("delete x", timeout=3)))
    t.start()
    while not brain.said:
        time.sleep(0.01)
    brain.goal_queue.put("yes")
    assert brain._check_for_user_input() is None
    t.join()
    assert result == [True]


# ── idle and sleep ───────────────────────────────────────────────

def test_idle_activities_and_boredom_happen(brain, monkeypatch):
    seen = {"think": 0, "timepass": 0, "bored": 0}

    def count(key):
        def inner(*a, **k):
            seen[key] += 1
        return inner
    monkeypatch.setattr(brain, "_autonomous_think", count("think"))
    monkeypatch.setattr(brain, "_do_timepass", count("timepass"))
    brain.behavior = SimpleNamespace(tick=lambda: None, thought_interval_multiplier=lambda: 1.0,
                                     emotion=SimpleNamespace(react=count("bored")))
    for _ in range(24):
        brain._tick()
    assert seen == {"think": 4, "timepass": 3, "bored": 2}


def test_sleeping_brain_dreams(brain, tmp_path):
    from cognition.dream import DreamEngine
    from emotion import EmotionEngine, MoodEngine, PersonalityModel
    episodes = [{"goal": g, "success": True, "steps": 1} for g in "abc"]
    memory = SimpleNamespace(
        episodic=SimpleNamespace(get_recent=lambda n: episodes, get_compressed=lambda n: []),
        short_term=SimpleNamespace(get_recent=lambda n, event_type=None: []),
        semantic=SimpleNamespace(get_facts=lambda n: [], get_self_notes=lambda: [],
                                 learn_fact=lambda f: None, add_self_note=lambda n: None))
    person = PersonalityModel(store_dir=str(tmp_path))
    mood = MoodEngine(person)
    behavior = SimpleNamespace(mood=mood, emotion=EmotionEngine(person, mood))
    engine = DreamEngine(memory, behavior, store_dir=str(tmp_path))
    engine.IDLE_THRESHOLD = 0
    reply = '{"narrative": "I float", "theme": "clouds", "insights": []}'
    message = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])
    engine._groq = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **k: message)))
    brain.dream_engine, brain.state, brain._energy = engine, CognitiveState.SLEEPING, 100
    brain._tick()
    assert engine.get_last_dream()["theme"] == "clouds"
    brain._tick()
    assert engine.stats()["total_dreams"] == 1            # cooldown


# ── LLM helper ───────────────────────────────────────────────────

def test_reasoning_models_get_room_to_answer(monkeypatch):
    monkeypatch.delenv("LLM_REASONING_EFFORT", raising=False)
    out = llm.tune({"model": "openai/gpt-oss-20b", "max_tokens": 40})
    assert out["reasoning_effort"] == "low" and out["max_tokens"] > 500
    assert llm.tune({"model": "qwen/x", "max_tokens": 40}) == {"model": "qwen/x", "max_tokens": 40}


def test_missing_key_fails_on_use_not_on_creation(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    client = llm.make_client()
    with pytest.raises(llm.LLMUnavailable):
        client.chat.completions.create(model="x", messages=[])


@pytest.mark.parametrize("text", ['{"a": 1}', '```json\n{"a": 1}\n```', 'Sure! {"a": 1} Hope that helps.'])
def test_parse_json(text):
    assert llm.parse_json(text) == {"a": 1}


@pytest.mark.parametrize("text", ["", None, "no json here"])
def test_parse_json_rejects_other_text(text):
    with pytest.raises(ValueError):
        llm.parse_json(text)


# ── hosted demo ──────────────────────────────────────────────────

def test_agent_imports_without_a_display():
    """The Linux demo image has no pyautogui; importing the agent must not need it."""
    import subprocess
    import sys
    code = "import sys; sys.modules['pyautogui'] = None; import agent"
    root = os.path.dirname(os.path.abspath(llm.__file__))
    res = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=100)
    assert res.returncode == 0, res.stderr[-800:]


# ── vector memory ────────────────────────────────────────────────

def test_vector_saves_are_throttled_and_flushed(tmp_path, monkeypatch):
    from memory.vector import VectorMemory
    mem = VectorMemory(str(tmp_path), autosave_seconds=60)
    writes = []
    real = mem._write
    monkeypatch.setattr(mem, "_write", lambda: (writes.append(1), real()))
    for i in range(20):
        mem.store_text(str(i), "event", f"text {i}")
    assert len(writes) == 1
    mem.flush()
    assert len(writes) == 2 and VectorMemory(str(tmp_path)).size == 20
