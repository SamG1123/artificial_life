"""Array index behind CueGraph's recall.

Holds, per trace, the numbers its score needs and, per cue, a posting list of
trace slots. It is a cache: everything here is derived from the traces. See
DESIGN.md for the formulas.
"""

from __future__ import annotations

import math

import numpy as np

from .types import Trace


class ScoreIndex:
    def __init__(self) -> None:
        self.slot: dict[str, int] = {}
        self.ids: list[str | None] = []
        self._free: list[int] = []
        self._length = np.zeros(64)
        self._importance = np.zeros(64)
        self._stated = np.zeros(64)
        self._log_merged = np.zeros(64)
        self._prev = np.full(64, -1, dtype=np.int64)
        self._next = np.full(64, -1, dtype=np.int64)
        # Access times. -inf is an unused cell: infinitely old, so it adds 0.
        self._access = np.full((64, 4), -np.inf)
        self._vectors: np.ndarray | None = None
        self._postings: dict[str, list] = {}    # cue -> [slots, length]

    # ── upkeep ────────────────────────────────────────────────────

    def _grow(self) -> None:
        for name in ("_length", "_importance", "_stated", "_log_merged",
                     "_prev", "_next", "_access", "_vectors"):
            old = getattr(self, name)
            if old is not None:
                setattr(self, name, np.concatenate([old, np.zeros_like(old)]))

    def add(self, trace: Trace) -> None:
        if self._free:
            slot = self._free.pop()
            self.ids[slot] = trace.id
        else:
            slot = len(self.ids)
            self.ids.append(trace.id)
            if slot == len(self._length):
                self._grow()
        self.slot[trace.id] = slot
        self.sync(trace)
        for label in trace.cues:
            self.add_posting(label, trace.id)

    def sync(self, trace: Trace) -> None:
        """Re-read a trace's numbers (not its postings) after it changed."""
        slot = self.slot[trace.id]
        self._length[slot] = len(trace.cues)
        self._importance[slot] = trace.importance
        self._stated[slot] = trace.stated or trace.created
        self._log_merged[slot] = math.log(max(1, trace.merged))
        self._prev[slot] = self.slot.get(trace.prev, -1)
        self._next[slot] = self.slot.get(trace.next, -1)
        times = trace.accesses or [trace.created]
        width = self._access.shape[1]
        if len(times) > width:
            extra = np.full((len(self._access), max(width, len(times) - width)), -np.inf)
            self._access = np.concatenate([self._access, extra], axis=1)
        self._access[slot] = -np.inf
        self._access[slot, : len(times)] = times
        if trace.vec is not None and self._vectors is None:
            self._vectors = np.zeros((len(self._length), len(trace.vec)), dtype=np.float32)
        if self._vectors is not None:
            self._vectors[slot] = 0.0 if trace.vec is None else trace.vec

    def remove(self, trace: Trace) -> None:
        slot = self.slot.pop(trace.id)
        self.ids[slot] = None
        self._free.append(slot)
        self._prev[slot] = self._next[slot] = -1
        if self._vectors is not None:
            self._vectors[slot] = 0.0
        for label in trace.cues:
            post = self._postings.get(label)
            if post is not None:
                slots = post[0][: post[1]]
                slots = slots[slots != slot]
                self._postings[label] = [slots, len(slots)]

    def add_posting(self, label: str, trace_id: str) -> None:
        post = self._postings.get(label)
        if post is None:
            return                              # built when first needed
        slots, n = post
        if n == len(slots):
            slots = post[0] = np.concatenate([slots, np.zeros(max(8, n), dtype=np.int64)])
        slots[n] = self.slot[trace_id]
        post[1] = n + 1

    def drop_postings(self, label: str) -> None:
        """Forget a cue's posting list; it is rebuilt from the graph when needed."""
        self._postings.pop(label, None)

    # ── scoring ───────────────────────────────────────────────────

    def _posting(self, label: str, index: dict[str, set[str]]) -> np.ndarray:
        post = self._postings.get(label)
        if post is None:
            slots = np.fromiter((self.slot[i] for i in index.get(label, ())), dtype=np.int64)
            post = self._postings[label] = [slots, len(slots)]
        return post[0][: post[1]]

    def evidence(self, weights: list[tuple[str, float]], index: dict[str, set[str]],
                 mean_length: float, params) -> tuple[np.ndarray, np.ndarray]:
        """BM25 evidence and plain matched weight, for every slot.

        *weights* lists (cue, activation * information).
        """
        size = len(self.ids)
        posts = [self._posting(label, index) for label, _ in weights]
        counts = [len(p) for p in posts]
        if not sum(counts):
            return np.zeros(size), np.zeros(size)
        slots = np.concatenate(posts)
        plain = np.bincount(slots, np.repeat([w for _, w in weights], counts), size)
        # Every cue occurs once in a trace, so the BM25 tf part depends on length only.
        b, k1 = params.length_norm, params.saturation
        tf = (k1 + 1.0) / (1.0 + k1 * (1.0 - b + b * self._length[:size] / mean_length))
        return plain * tf, plain

    def similarity(self, vector: np.ndarray | None) -> np.ndarray | None:
        """Cosine similarity of every slot's text to *vector*, if texts are embedded."""
        if vector is None or self._vectors is None:
            return None
        return np.maximum(self._vectors[: len(self.ids)] @ vector, 0.0).astype(float)

    def share_with_neighbours(self, scores: np.ndarray, forward: float, back: float) -> np.ndarray:
        """Give each memory part of the scores of the one before it and the one after."""
        size = len(scores)
        padded = np.append(scores, 0.0)         # slot -1 (no neighbour) reads the 0
        return scores + forward * padded[self._prev[:size]] + back * padded[self._next[:size]]

    def prior(self, slots: np.ndarray, now: float, params) -> np.ndarray:
        hours = np.maximum(now - self._stated[slots], 60.0) / 3600.0
        return (params.importance_weight * (self._importance[slots] - 0.5)
                - params.recency_weight * np.log(hours))

    def strength(self, slots: np.ndarray, now: float, params) -> np.ndarray:
        """CueGraph.strength for many traces at once."""
        hours = np.maximum(now - self._access[slots], 60.0) / 3600.0
        return (0.6 * np.log((hours ** -params.decay_d).sum(axis=1))
                + 1.5 * (self._importance[slots] - 0.5) + 0.3 * self._log_merged[slots])
