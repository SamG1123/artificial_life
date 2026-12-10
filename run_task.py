"""Run automation tasks from the command line.

Usage:
    python run_task.py "find the 5 largest files in my Downloads folder"
    python run_task.py                # interactive: type one task after another
    python run_task.py --yes "..."    # approve risky actions without asking (blocked ones stay blocked)

Risky actions (non-read-only shell commands, overwriting files) ask for
confirmation. Destructive commands (rm -rf, format, shutdown...) are always blocked.
"""

from __future__ import annotations

import argparse
import json
import sys

from automation.task_agent import DEFAULT_MAX_STEPS, Step, TaskAgent


def _short(value, limit: int) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = text.replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _print_step(step: Step) -> None:
    args = ", ".join(f"{k}={_short(v, 60)}" for k, v in step.args.items())
    print(f"  -> {step.tool}({args})", flush=True)
    print(f"     {_short(step.result, 160)}", flush=True)


def _confirm(reason: str) -> bool:
    try:
        answer = input(f"  ? Allow: {reason}  [y/N] ").strip().lower()
    except EOFError:
        return False
    return answer in ("y", "yes")


def main() -> int:
    # Windows consoles default to cp1252; don't crash on characters it can't show.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="Run an automation task with the TaskAgent.")
    parser.add_argument("task", nargs="*", help="the task, in plain language")
    parser.add_argument("--yes", action="store_true", help="approve actions that normally ask first")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--quiet", action="store_true", help="only print the final answer")
    args = parser.parse_args()

    agent = TaskAgent(
        max_steps=args.max_steps,
        confirm=_confirm,
        auto_approve=args.yes,
        on_step=None if args.quiet else _print_step,
    )

    def run(task: str) -> bool:
        result = agent.run(task)
        mark = "DONE" if result.success else "FAILED"
        print(f"\n[{mark}] ({len(result.steps)} steps, {result.seconds:.0f}s)\n{result.answer}\n")
        return result.success

    try:
        if args.task:
            return 0 if run(" ".join(args.task)) else 1
        print("Type a task and press Enter. Ctrl+C or 'exit' to quit.")
        while True:
            try:
                task = input("task> ").strip()
            except EOFError:
                break
            if task.lower() in ("exit", "quit"):
                break
            if task:
                run(task)
        return 0
    except KeyboardInterrupt:
        print("\nStopped.")
        return 130
    finally:
        agent.close()


if __name__ == "__main__":
    sys.exit(main())
