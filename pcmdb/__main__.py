"""MQL shell.

    python -m pcmdb                          # the agent's memory (memory_store/pcmdb)
    python -m pcmdb --path some/dir          # another database
    python -m pcmdb 'RECALL "alice" LIMIT 3' # run one query and exit
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from pcmdb_engine import PCMDBLocked, PCMDBReadOnly

from .db import PCMDB
from .mql import MQLError, execute

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "memory_store", "pcmdb")


def _print(result: dict) -> None:
    if result.get("op") == "RECALL":
        print(f"null probability: {result['null_probability']:.2f}")
        for h in result["hits"]:
            body = h["raw"] or h["gist"] or ", ".join(h["cues"])
            print(f"  {h['probability']:.3f}  [{h['id']}] ({h['kind']}, via {h['via']}) {body[:120]}")
        rec = result.get("reconstruction")
        if rec:
            print(f"reconstruction (confidence {rec.get('confidence', 0):.2f}):")
            print(f"  {rec.get('memory') or rec.get('note', '')}")
            for c in rec.get("cues", [])[:10]:
                print(f"    {c['probability']:.2f}  {c['label']:<20} {c['kind']:<9} {c['status']}")
        return
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m pcmdb", description="PCMDB MQL shell")
    ap.add_argument("query", nargs="*", help="one MQL query to run")
    ap.add_argument("--path", default=DEFAULT_PATH)
    args = ap.parse_args()

    try:
        db = PCMDB(args.path)
    except PCMDBLocked as e:
        print(f"{e}\nOpened read-only. To change memories, use /mql in the agent's text mode.",
              file=sys.stderr)
        db = PCMDB(args.path, read_only=True)

    if args.query:
        try:
            _print(execute(db, " ".join(args.query)))
        except (MQLError, PCMDBReadOnly) as e:
            sys.exit(f"MQL error: {e}")
        db.close()
        return

    print(f"PCMDB at {args.path}  {db.stats()['traces']} memories. Type HELP or EXIT.")
    while True:
        try:
            line = input("mql> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.upper() in {"EXIT", "QUIT"}:
            break
        if line.upper() == "HELP":
            from . import mql
            print(mql.__doc__)
            continue
        try:
            _print(execute(db, line))
        except (MQLError, PCMDBReadOnly) as e:
            print(f"MQL error: {e}")
    db.close()


if __name__ == "__main__":
    main()
