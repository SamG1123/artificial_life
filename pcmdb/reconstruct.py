"""Memory reconstruction, with no LLM.

Reconstruction is pattern completion over the cue graph (PCGM):
each cue gets the probability that it belonged to the remembered event.
This module turns that into a readable result:

* the strongest trace's text or gist, while consolidation hasn't dropped it
* otherwise a description assembled from the completed cues, grouped by kind
* the cues the evidence supports, kept apart from the ones that were inferred

Anything that wants fluent prose (the agent's own LLM, for example) can work
from this output outside the database.
"""

from __future__ import annotations

import time

from .types import RecallResult


def humanize_age(ts: float, now: float | None = None) -> str:
    secs = max(0.0, (now or time.time()) - ts)
    if secs < 90:
        return "just now"
    if secs < 3600:
        return f"{int(secs // 60)} minutes ago"
    if secs < 86400:
        h = int(secs // 3600)
        return f"{h} hour{'s' if h != 1 else ''} ago"
    if secs < 86400 * 14:
        d = int(secs // 86400)
        return f"{d} day{'s' if d != 1 else ''} ago"
    if secs < 86400 * 60:
        return f"{int(secs // 604800)} weeks ago"
    return time.strftime("%Y-%m-%d", time.localtime(ts))


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def describe(cues: list[tuple[str, str, float, str]]) -> str:
    """Assemble a description from completed cues (used once text is gone)."""
    by_kind: dict[str, list[str]] = {}
    for label, kind, _, _ in cues:
        by_kind.setdefault(kind, []).append(label)
    parts = []
    who = by_kind.get("entity", []) + by_kind.get("tag", [])
    what = by_kind.get("keyword", []) + by_kind.get("artifact", []) + by_kind.get("number", [])
    if who:
        parts.append("involving " + _join(who[:4]))
    if what:
        parts.append("about " + _join(what[:5]))
    if by_kind.get("emotion"):
        parts.append("feeling " + _join(by_kind["emotion"][:2]))
    if by_kind.get("time"):
        parts.append("on a " + " ".join(by_kind["time"][:2]))
    if by_kind.get("negation"):
        parts.append("with something negated")
    return ("A memory " + ", ".join(parts) + ".") if parts else ""


def reconstruct(result: RecallResult, completed: list[tuple[str, str, float, str]]) -> dict:
    """*completed* lists (label, kind, probability, status), most likely first."""
    cue_hits = [h for h in result.hits if h.via == "cue"]
    if not cue_hits or result.null_probability > 0.6:
        return {"memory": "", "confidence": 0.0 if not cue_hits else round(cue_hits[0].probability, 3),
                "cues": [], "supported": [], "inferred": [], "source": "pcgm",
                "note": "No stored memory matches these cues well enough."}

    known = [c for c in completed if c[3] != "inferred"]
    inferred = [c for c in completed if c[3] == "inferred"]
    top = cue_hits[0]

    text = top.raw or top.gist or describe(known)
    if inferred:
        text += " Possibly also: " + ", ".join(c[0] for c in inferred[:4]) + "."
    return {
        "memory": text,
        "confidence": round(top.probability, 3),
        "cues": [{"label": l, "kind": k, "probability": round(p, 3), "status": s}
                 for l, k, p, s in completed],
        "supported": [c[0] for c in known],
        "inferred": [c[0] for c in inferred],
        "trace": top.id,
        "source": "pcgm",
    }
