"""TaskAgent — give it a task in plain language and it gets it done.

Loop:  LLM picks a tool  ->  safety check (allow / ask user / block)
       ->  run tool  ->  feed result back  ->  repeat until `finish`.

Uses Groq's native tool calling, so the model's actions arrive as structured
function calls instead of JSON parsed out of free text.

It also exposes the attributes the CognitiveBrain expects from an executor
(`execute_goal`, `goal_completed`, `action_history`, `exp_logger`), so it can
replace AutomationExecutor inside the full agent.
"""

from __future__ import annotations

import json
import os
import platform
import re
import time
from dataclasses import dataclass, field
from typing import Callable

from dotenv import load_dotenv

from automation.tools import ToolBox
from config import GROQ_AGENT_MODEL, GROQ_FAST_MODEL
from decision.safety import SafetyVerdict
from logging_config import get_logger

load_dotenv()
log = get_logger("task_agent")

DEFAULT_MAX_STEPS = 25
FULL_RESULTS_KEPT = 2        # most recent tool results kept in full
OLD_RESULT_CHARS = 400       # older tool results are cut to this length

FINISH_TOOL = {
    "type": "function",
    "function": {
        "name": "finish",
        "description": (
            "Call when the task is complete, or cannot be completed. `answer` is what the "
            "user reads: the result, the facts found, or why it failed."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "success": {"type": "boolean"},
            },
            "required": ["answer", "success"],
        },
    },
}


@dataclass
class Step:
    tool: str
    args: dict
    result: str
    verdict: str = "allow"


@dataclass
class TaskResult:
    goal: str
    success: bool
    answer: str
    steps: list[Step] = field(default_factory=list)
    seconds: float = 0.0


def _system_prompt() -> str:
    try:
        import pyautogui as pag
        w, h = pag.size()
        screen = f"{w}x{h}"
    except Exception:
        screen = "unknown"
    return f"""You are an automation agent that completes tasks on the user's computer by calling tools.

Environment:
- OS: {platform.system()} {platform.release()}; shell tool runs {"PowerShell" if os.name == "nt" else "sh"}
- Home folder: {os.path.expanduser("~")}
- Working folder: {os.getcwd()}
- Screen: {screen}
- Now: {time.strftime("%A %Y-%m-%d %H:%M")}

How to work:
1. Prefer direct tools over the GUI: run_shell, read_file/write_file/list_dir, web_search/fetch_url
   are faster and more reliable than clicking around.
2. To LOOK UP information, use web_search and fetch_url (seconds). Only use browser_* tools when you
   must INTERACT with a website (log-ins, forms, buttons, pages that need JavaScript), or the user asks
   for the browser.
   Refer to page elements by the numbers returned by browser_read/browser_open.
3. Desktop apps: open_app, then window_controls to see the window's buttons/fields/text (fast, exact),
   then click_control / type_text / press_keys, always naming the target `window`. Use screen_read and
   click_text (OCR, slow) only when window_controls can't see what you need. Never alt-tab: use
   list_windows and focus_window. Re-check with window_controls after important steps.
   Don't touch windows unrelated to the task.
4. Check results. If a tool returns an ERROR or the user declined an action, try another approach
   or explain the problem. Never claim something worked without evidence from a tool result.
5. Never invent facts. Information you report must come from tool results.
6. Call one tool at a time. Always end by calling the finish tool (never write the final answer as
   plain text). The answer should be concise and useful: the actual information found, file paths
   written, etc."""


class TaskAgent:
    """Runs a task to completion with tools. Reusable across tasks."""

    def __init__(
        self,
        *,
        model: str | None = None,
        max_steps: int = DEFAULT_MAX_STEPS,
        confirm: Callable[[str], bool] | None = None,
        auto_approve: bool = False,
        on_step: Callable[[Step], None] | None = None,
        speak: Callable[[str], None] | None = None,
        experience_logger=None,
        toolbox: ToolBox | None = None,
    ):
        from groq import Groq

        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"), max_retries=2, timeout=60.0)
        self.default_model = model or GROQ_AGENT_MODEL
        self.fallback_model = GROQ_FAST_MODEL
        self.model = self.default_model
        self.max_steps = max_steps
        self.confirm = confirm
        self.auto_approve = auto_approve
        self.on_step = on_step
        self.speak = speak
        self.toolbox = toolbox or ToolBox()
        self._schemas = self.toolbox.schemas() + [FINISH_TOOL]

        # Executor-compatible state for CognitiveBrain
        self.exp_logger = experience_logger
        self.goal: str | None = None
        self.goal_completed = False
        self.action_history: list[dict] = []
        self.last_answer = ""
        self.last_result: TaskResult | None = None

    # ── Executor-compatible API ───────────────────────────────────

    def execute_goal(self, goal: str) -> TaskResult:
        return self.run(goal)

    # ── Main loop ─────────────────────────────────────────────────

    def run(self, goal: str) -> TaskResult:
        start = time.time()
        self.model = self.default_model  # a rate-limit fallback lasts for one task only
        self.goal = goal
        self.goal_completed = False
        self.action_history = []
        self.last_answer = ""
        steps: list[Step] = []
        messages: list[dict] = [
            {"role": "system", "content": _system_prompt()},
            {"role": "user", "content": goal},
        ]
        log.info("TASK: %s", goal)
        result: TaskResult | None = None
        malformed = 0
        nudged = 0
        llm_retries = 0

        for step_no in range(1, self.max_steps + 1):
            self._compact(messages)
            t_llm = time.time()
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=self._schemas,
                    tool_choice="auto",
                    parallel_tool_calls=False,
                    temperature=0.1,
                    max_tokens=1024,
                )
            except Exception as e:
                if any(k in str(e) for k in ("tool_use_failed", "Parsing failed", "failed_generation")) \
                        and malformed < 3:
                    # The model produced an invalid tool call; ask it to retry.
                    malformed += 1
                    messages.append({"role": "user", "content":
                                     "Your last tool call was malformed. Call exactly one tool with valid JSON arguments."})
                    continue
                err = str(e)
                if ("429" in err or "rate limit" in err.lower()) and llm_retries < 4:
                    llm_retries += 1
                    if self.model != self.fallback_model:
                        # The fallback model has its own quota: switch instead of waiting.
                        log.warning("Rate limited on %s; switching to %s", self.model, self.fallback_model)
                        self.model = self.fallback_model
                        continue
                    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", err)
                    wait = min(90.0, (int(m.group(1) or 0) * 60 + float(m.group(2))) if m else 15.0) + 1
                    log.warning("Rate limited; waiting %.0fs", wait)
                    time.sleep(wait)
                    continue
                transient = any(k in err.lower() for k in
                                ("timed out", "timeout", "connection", "502", "503", "504"))
                if transient and llm_retries < 4:
                    llm_retries += 1
                    wait = 3 * llm_retries
                    log.warning("LLM call failed (%s); retrying in %ds", e, wait)
                    time.sleep(wait)
                    continue
                log.error("LLM call failed: %s", e)
                result = TaskResult(goal, False, f"I couldn't reach the language model: {e}", steps)
                break

            log.info("step %d: LLM %.1fs (%s tokens)", step_no, time.time() - t_llm,
                     getattr(getattr(resp, "usage", None), "total_tokens", "?"))
            msg = resp.choices[0].message
            calls = msg.tool_calls or []
            if not calls:
                # Plain text with no tool call: treat it as the final answer.
                text = (msg.content or "").strip()
                success = True
                try:  # the model sometimes writes finish's arguments as plain JSON text
                    data = json.loads(text.strip("`").removeprefix("json").strip())
                    if isinstance(data, dict) and "answer" in data:
                        text = str(data["answer"]).strip()
                        success = bool(data.get("success", True))
                except ValueError:
                    pass
                if not text and nudged < 2:
                    nudged += 1
                    messages.append({"role": "user", "content": "Call the finish tool with your answer."})
                    continue
                result = TaskResult(goal, success, text or "Done.", steps)
                break

            call = calls[0]  # one at a time keeps observe -> act ordering honest
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [{
                    "id": call.id, "type": "function",
                    "function": {"name": call.function.name, "arguments": call.function.arguments or "{}"},
                }],
            })
            name = self._clean_tool_name(call.function.name)
            try:
                args = json.loads(call.function.arguments or "{}") or {}
                if not isinstance(args, dict):
                    raise ValueError("arguments must be an object")
                args = {k: v for k, v in args.items() if k and k.strip()}  # drop junk like {"": ""}
            except (json.JSONDecodeError, ValueError) as e:
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": f"ERROR: invalid JSON arguments: {e}"})
                continue

            if name == "finish":
                answer = str(args.get("answer", "")).strip()
                if len(answer) < 3 and nudged < 2:
                    nudged += 1
                    messages.append({"role": "tool", "tool_call_id": call.id, "content":
                                     "ERROR: answer is empty. Call finish again with the actual result for the user."})
                    continue
                result = TaskResult(goal, bool(args.get("success", True)), answer or "Done.", steps)
                break

            step = self._run_tool(name, args)
            steps.append(step)
            self._record(step_no, step)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": step.result})
        else:
            result = TaskResult(goal, False,
                                f"I stopped after {self.max_steps} steps without finishing.", steps)

        result.seconds = time.time() - start
        self.goal_completed = result.success
        self.last_answer = result.answer
        self.last_result = result
        log.info("TASK %s in %d steps: %s", "DONE" if result.success else "FAILED",
                 len(steps), result.answer[:200])
        if self.speak:
            self.speak(result.answer)
        return result

    # ── helpers ───────────────────────────────────────────────────

    def _run_tool(self, name: str, args: dict) -> Step:
        verdict, reason = self.toolbox.check(name, args)
        if verdict == SafetyVerdict.BLOCK:
            step = Step(name, args, f"BLOCKED by safety rules: {reason}", "block")
            log.warning("blocked %s args=%s: %s", name, json.dumps(args, ensure_ascii=False)[:300], reason)
        elif verdict == SafetyVerdict.CONFIRM and not self._approved(reason):
            step = Step(name, args, f"DECLINED: the user did not approve '{reason}'. Try another way or finish.",
                        "declined")
        else:
            label = "confirmed" if verdict == SafetyVerdict.CONFIRM else "allow"
            t_tool = time.time()
            step = Step(name, args, self.toolbox.run(name, args), label)
            log.info("tool %s %.1fs args=%s -> %s", name, time.time() - t_tool,
                     json.dumps(args, ensure_ascii=False)[:300], step.result[:200].replace("\n", " "))
        if self.on_step:
            try:
                self.on_step(step)
            except Exception:
                pass
        return step

    def _approved(self, reason: str) -> bool:
        if self.auto_approve:
            return True
        if self.confirm is None:
            return False
        try:
            return bool(self.confirm(reason))
        except Exception:
            return False

    def _record(self, step_no: int, step: Step) -> None:
        failed = step.result.startswith(("ERROR", "BLOCKED", "DECLINED"))
        action = {"action": step.tool, **step.args}
        self.action_history.append({"step": step_no, "action": action, "result": step.result[:300]})
        if self.exp_logger is not None:
            try:
                self.exp_logger.log(goal=self.goal or "", step=step_no, world_state={},
                                    action=action, result=step.result[:500], success=not failed,
                                    domain="tool", risk=step.verdict)
            except Exception:
                pass

    def _clean_tool_name(self, raw: str) -> str:
        """gpt-oss sometimes emits names like 'functions.finish' or 'name=functions.finish'."""
        name = (raw or "").strip()
        for sep in ("=", ".", ":"):
            name = name.rsplit(sep, 1)[-1]
        name = name.strip(" '\"<>|")
        return name if (name == "finish" or name in self.toolbox.tools) else raw

    @staticmethod
    def _compact(messages: list[dict]) -> None:
        """Shorten old tool results so long tasks stay within token limits."""
        tool_idx = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
        for i in tool_idx[:-FULL_RESULTS_KEPT]:
            content = messages[i]["content"]
            if len(content) > OLD_RESULT_CHARS:
                messages[i]["content"] = content[:OLD_RESULT_CHARS] + " ... [older result shortened]"

    def close(self) -> None:
        self.toolbox.close()
