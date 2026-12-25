"""Array index behind CueGraph's recall: the DESIGN.md formula, in bulk.

Holds, per trace, the numbers its score needs and, per cue, a posting list of
(trace slot, salience). It is a cache: everything here is derived from the
traces, and it computes the same scores as the formula taken trace by trace.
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
        self._total = np.ones(64)
        self._importance = np.zeros(64)
        self._log_merged = np.zeros(64)
        # Access times. -inf is an unused cell: infinitely old, so it adds 0.
        self._access = np.full((64, 4), -np.inf)
        self._postings: dict[str, list] = {}    # cue -> [slots, saliences, length]

    # ── upkeep ────────────────────────────────────────────────────

    def add(self, trace: Trace) -> None:
        if self._free:
            slot = self._free.pop()
            self.ids[slot] = trace.id
        else:
            slot = len(self.ids)
            self.ids.append(trace.id)
            if slot == len(self._total):
                self._total = np.concatenate([self._total, np.ones(slot)])
                self._importance = np.concatenate([self._importance, np.zeros(slot)])
                self._log_merged = np.concatenate([self._log_merged, np.zeros(slot)])
                self._access = np.concatenate([self._access, np.full_like(self._access, -np.inf)])
        self.slot[trace.id] = slot
        self.sync(trace)
        for label, sal in trace.cues.items():
            self.add_posting(label, trace.id, sal)

    def sync(self, trace: Trace) -> None:
        """Re-read a trace's numbers (not its postings) after it changed."""
        slot = self.slot[trace.id]
        self._total[slot] = sum(trace.cues.values()) or 1.0
        self._importance[slot] = trace.importance
        self._log_merged[slot] = math.log(max(1, trace.merged))
        times = trace.accesses or [trace.created]
        width = self._access.shape[1]
        if len(times) > width:
            extra = np.full((len(self._access), max(width, len(times) - width)), -np.inf)
            self._access = np.concatenate([self._access, extra], axis=1)
        self._access[slot] = -np.inf
        self._access[slot, : len(times)] = times

    def remove(self, trace: Trace) -> None:
        slot = self.slot.pop(trace.id)
        self.ids[slot] = None
        self._free.append(slot)
        for label in trace.cues:
            post = self._postings.get(label)
            if post is not None:
                slots, sals, n = post
                keep = slots[:n] != slot
                self._postings[label] = [slots[:n][keep], sals[:n][keep], int(keep.sum())]

    def add_posting(self, label: str, trace_id: str, salience: float) -> None:
        post = self._postings.get(label)
        if post is None:
            return                              # built when first needed
        slots, sals, n = post
        if n == len(slots):
            room = max(8, n)
            slots = post[0] = np.concatenate([slots, np.zeros(room, dtype=np.int64)])
            sals = post[1] = np.concatenate([sals, np.zeros(room)])
        slots[n], sals[n] = self.slot[trace_id], salience
        post[2] = n + 1

    def drop_postings(self, label: str) -> None:
        """Forget a cue's posting list; it is rebuilt from the traces when needed."""
        self._postings.pop(label, None)

    # ── scoring ───────────────────────────────────────────────────

    def _posting(self, label: str, index: dict[str, set[str]], traces: dict[str, Trace]):
        post = self._postings.get(label)
        if post is None:
            ids = list(index.get(label, ()))
            post = [np.array([self.slot[i] for i in ids], dtype=np.int64),
                    np.array([traces[i].cues.get(label, 0.0) for i in ids], dtype=float), len(ids)]
            self._postings[label] = post
        return post[0][: post[2]], post[1][: post[2]]

    def log_likelihood(self, weights: list[tuple[str, float, float]], index, traces
                       ) -> tuple[np.ndarray, np.ndarray]:
        """Slots holding any of the cues, and sum_c a * log(1 + k * P(c|m)) for each.

        *weights* lists (cue, activation a, k = lambda / P(c)).
        """
        posts = [self._posting(label, index, traces) for label, _, _ in weights]
        sizes = [len(slots) for slots, _ in posts]
        if not sum(sizes):
            return np.empty(0, dtype=np.int64), np.empty(0)
        slots = np.concatenate([p[0] for p in posts])
        sals = np.concatenate([p[1] for p in posts])
        act = np.repeat([a for _, a, _ in weights], sizes)
        k = np.repeat([k for _, _, k in weights], sizes)
        ll = np.bincount(slots, act * np.log1p(k * sals / self._total[slots]), len(self.ids))
        found = np.flatnonzero(np.bincount(slots, minlength=len(self.ids)))
        return found, ll[found]

    def prior(self, slots: np.ndarray, now: float, params) -> np.ndarray:
        """CueGraph.prior for many traces at once."""
        hours = np.maximum(now - self._access[slots], 60.0) / 3600.0
        recency = 1.0 / np.sqrt(hours) if params.decay_d == 0.5 else hours ** -params.decay_d
        return (params.prior_weight * np.log(recency.sum(axis=1))
                + params.importance_weight * (self._importance[slots] - 0.5)
                + 0.3 * self._log_merged[slots])
