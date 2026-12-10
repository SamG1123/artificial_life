"""Text-only runner for quick command testing.

Usage:
    python text_mode.py
"""

from __future__ import annotations

from agent import AgentController


def _show_recall(agent: AgentController, cues: str) -> None:
    """Associative recall with pattern-completed reconstruction, straight from PCMDB."""
    result = agent.memory.recall_associative(cues, limit=5, reconstruct=True)
    print(f"  no-memory probability: {result.get('null_probability', 1.0):.2f}")
    for h in result.get("hits", []):
        body = h.get("raw") or h.get("gist") or ", ".join(h.get("cues", []))
        print(f"  {h['probability']:.2f}  ({h['kind']}, via {h['via']}) {body[:110]}")
    rec = result.get("reconstruction") or {}
    if rec.get("memory"):
        print(f"  reconstructed: {rec['memory']}")


def _run_mql(agent: AgentController, query: str) -> None:
    import json

    if agent.memory.pcmdb is None:
        print("  PCMDB is disabled (PCMDB_ENABLED=0).")
        return
    try:
        print(json.dumps(agent.memory.pcmdb.mql(query), indent=2, default=str)[:3000])
    except ValueError as e:
        print(f"  MQL error: {e}")


def main() -> None:
    agent = AgentController()

    # Disable voice-listening path for text-only testing.
    agent.ears.sleep = True
    agent.start()

    print("Text mode started. Type commands and press Enter.")
    print("Special commands: /exit, /quit, /status, /recall <cues>, /mql <query>")

    try:
        while True:
            msg = input("you> ").strip()
            if not msg:
                continue

            if msg.lower() in {"/exit", "/quit"}:
                break

            if msg.lower() == "/status":
                st = agent.status()
                print(
                    f"state={st.get('brain_state')} mood={st.get('mood')} "
                    f"goal={st.get('current_goal') or 'None'}"
                )
                continue

            if msg.lower().startswith("/recall "):
                _show_recall(agent, msg[8:].strip())
                continue

            if msg.lower().startswith("/mql "):
                _run_mql(agent, msg[5:].strip())
                continue

            agent.send_message(msg)
    except KeyboardInterrupt:
        pass
    finally:
        agent.stop()


if __name__ == "__main__":
    main()
