"""CLI to inspect policy events logged by ExperienceLogger.

Usage examples:
  # Aggregate counts for the last 7 days
  python tools/policy_events.py --aggregate

  # Show the last 20 policy events
  python tools/policy_events.py --tail 20

  # Filter by event name and output JSON
  python tools/policy_events.py --tail 50 --event repair_failed --json
"""
from __future__ import annotations

import argparse
import json
from learning.experience import ExperienceLogger


def main():
    p = argparse.ArgumentParser(description="Inspect policy_event entries")
    p.add_argument("--aggregate", action="store_true", help="Aggregate counts over recent log files")
    p.add_argument("--days", type=int, default=7, help="Number of days to include when aggregating or tailing")
    p.add_argument("--tail", type=int, default=0, help="Show the last N policy events (0 disables)")
    p.add_argument("--event", type=str, default=None, help="Filter to a single event name when tailing")
    p.add_argument("--json", action="store_true", help="Output JSON instead of pretty text")
    args = p.parse_args()

    logger = ExperienceLogger()

    if args.aggregate:
        counts = logger.aggregate_policy_events(days=args.days)
        if args.json:
            print(json.dumps(counts, indent=2))
            return
        print("Policy event counts (last %d days):" % args.days)
        for k, v in sorted(counts.items(), key=lambda t: -t[1]):
            print(f"  {k}: {v}")
        return

    if args.tail > 0:
        # Collect entries from iter_entries and keep the last N matching policy events
        hits = []
        for entry in logger.iter_entries(days=args.days):
            try:
                if entry.get("type") != "policy_event":
                    continue
                if args.event and entry.get("event") != args.event:
                    continue
                hits.append(entry)
            except Exception:
                continue

        tail = hits[-args.tail:]
        if args.json:
            print(json.dumps(tail, indent=2))
            return
        for e in tail:
            ts = e.get("ts")
            evt = e.get("event")
            details = e.get("details") or {}
            print(f"{ts:.0f}  {evt}  {details}")
        return

    # Default: show in-memory counts from the current logger instance
    stats = logger.stats
    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        print("Experience stats:")
        for k, v in stats.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
