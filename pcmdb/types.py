"""Data types shared by the PCGM core and the PCMDB layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Kinds a cue can have, most specific first. When the same label is seen
# with two kinds, the more specific one wins.
CUE_KINDS = ("entity", "artifact", "emotion", "tag", "keyword", "number", "time", "negation")


def kind_rank(kind: str) -> int:
    try:
        return CUE_KINDS.index(kind)
    except ValueError:
        return len(CUE_KINDS)


@dataclass
class Cue:
    label: str
    kind: str = "keyword"
    df: int = 0                 # number of traces that contain this cue
    created: float = 0.0
    last_seen: float = 0.0

    def to_dict(self) -> dict:
        return {"label": self.label, "kind": self.kind, "df": self.df,
                "created": self.created, "last_seen": self.last_seen}

    @classmethod
    def from_dict(cls, d: dict) -> "Cue":
        return cls(d["label"], d.get("kind", "keyword"), int(d.get("df", 0)),
                   float(d.get("created", 0.0)), float(d.get("last_seen", 0.0)))


@dataclass
class Trace:
    """One memory: a sparse set of weighted cues, optionally with text."""

    id: str
    cues: dict[str, float]                  # cue label -> salience 0..1
    created: float
    gist: str = ""
    raw: str | None = None                  # dropped by consolidation (PCGM mode)
    kind: str = "event"
    importance: float = 0.5
    valence: float = 0.0                    # -1..1 emotional tone
    accesses: list[float] = field(default_factory=list)
    links: dict[str, float] = field(default_factory=dict)   # trace id -> weight
    prev: str | None = None
    next: str | None = None
    merged: int = 1                         # how many traces were merged into this one
    meta: dict = field(default_factory=dict)
    order: list[str] = field(default_factory=list)  # cues in the order the text named them
    sig: str | None = ""                    # hash of the words the cues don't cover (None = unknown)
    stated: float = 0.0                     # when it was last told (0 = when created)
    vec: Any = field(default=None, repr=False, compare=False)   # embedding of the text, if any

    def to_dict(self) -> dict:
        return {
            "id": self.id, "cues": self.cues, "created": self.created,
            "gist": self.gist, "raw": self.raw, "kind": self.kind,
            "importance": self.importance, "valence": self.valence,
            "accesses": self.accesses, "links": self.links,
            "prev": self.prev, "next": self.next, "merged": self.merged,
            "meta": self.meta, "order": self.order, "sig": self.sig,
            "stated": self.stated,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Trace":
        return cls(
            id=d["id"], cues={k: float(v) for k, v in d.get("cues", {}).items()},
            created=float(d.get("created", 0.0)), gist=d.get("gist", ""),
            raw=d.get("raw"), kind=d.get("kind", "event"),
            importance=float(d.get("importance", 0.5)),
            valence=float(d.get("valence", 0.0)),
            accesses=[float(t) for t in d.get("accesses", [])],
            links={k: float(v) for k, v in d.get("links", {}).items()},
            prev=d.get("prev"), next=d.get("next"),
            merged=int(d.get("merged", 1)), meta=d.get("meta", {}) or {},
            order=list(d.get("order", [])), sig=d.get("sig"),
            stated=float(d.get("stated", 0.0)),
        )


@dataclass
class Hit:
    """One recalled memory with its posterior probability."""

    id: str
    probability: float
    score: float
    gist: str
    raw: str | None
    kind: str
    created: float
    importance: float
    matched: list[tuple[str, float]]        # cues that supported this memory
    cues: list[str]                         # the trace's strongest cues
    via: str = "cue"                        # "cue", "meaning", "temporal" or "link"

    def to_dict(self) -> dict:
        return {
            "id": self.id, "probability": round(self.probability, 4),
            "score": round(self.score, 4), "gist": self.gist, "raw": self.raw,
            "kind": self.kind, "created": self.created,
            "importance": self.importance,
            "matched": [[c, round(a, 3)] for c, a in self.matched],
            "cues": self.cues, "via": self.via,
        }


@dataclass
class RecallResult:
    query_cues: dict[str, float]
    activated: list[tuple[str, float]]      # cue -> activation, strongest first
    hits: list[Hit]
    null_probability: float                 # P("no stored memory matches")

    @property
    def confidence(self) -> float:
        return self.hits[0].probability if self.hits else 0.0

    def to_dict(self) -> dict:
        return {
            "query_cues": self.query_cues,
            "activated": [[c, round(a, 3)] for c, a in self.activated],
            "hits": [h.to_dict() for h in self.hits],
            "null_probability": round(self.null_probability, 4),
            "confidence": round(self.confidence, 4),
        }
