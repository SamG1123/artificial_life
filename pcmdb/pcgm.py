"""PCGM: Probabilistic Cue Graph Memory, the research core of PCMDB.

Pure in-memory algorithms, with no I/O, locking or LLM calls:

* memories (traces) are sparse sets of weighted cues
* cues are linked by Hebbian co-occurrence weights
* recall = cue matching -> spreading activation -> Bayesian posterior
  over traces, with a "no memory" null hypothesis
* prediction = recall + temporal successors + anticipated cues

See DESIGN.md for the maths.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .scoring import ScoreIndex
from .types import Cue, Hit, RecallResult, Trace, kind_rank


@dataclass
class PCGMParams:
    hops: int = 2                 # spreading-activation depth
    hop_decay: float = 0.5        # activation kept per hop
    max_active: int = 64          # cues kept active after spreading
    fuzzy_threshold: float = 0.70 # min cosine for a fuzzy cue match
    fuzzy_top: int = 3            # fuzzy matches per query cue
    min_fuzzy_len: int = 4        # shorter query cues must match exactly
    alpha: float = 0.8            # Jelinek-Mercer smoothing weight
    prior_weight: float = 0.6     # weight of base-level activation in the prior
    importance_weight: float = 1.5
    decay_d: float = 0.5          # ACT-R base-level decay
    null_score: float = 1.5       # log-score of "no memory matches"
    temperature: float = 1.0
    hebbian_lr: float = 0.2
    max_pair_cues: int = 12       # only the strongest cues of a trace get linked
    context_weight: float = 0.3   # activation given to context cues (mood, time)


@dataclass
class Changes:
    """What changed since the last save, so PCMDB can log just that."""
    traces: dict[str, None] = field(default_factory=dict)   # changed, added or removed, in order
    cues: set[str] = field(default_factory=set)
    new_cues: set[str] = field(default_factory=set)     # subset of cues: vector is new too
    pairs: set[tuple[str, str]] = field(default_factory=set)
    full: bool = False                                  # too broad to list


class CueGraph:
    def __init__(self, embedder=None, params: PCGMParams | None = None):
        self.embedder = embedder
        self.params = params or PCGMParams()
        self.cues: dict[str, Cue] = {}
        self.traces: dict[str, Trace] = {}
        self.assoc: dict[str, dict[str, float]] = {}
        self.index: dict[str, set[str]] = {}
        self.vectors: dict[str, np.ndarray] = {}
        self._matrix_labels: list[str] = []
        self._matrix: np.ndarray | None = None      # may have spare rows at the end
        self.vectors_rev = 0                        # changes whenever the vectors do
        self._total_cue_entries = 0
        self._scores = ScoreIndex()
        self.changes: Changes | None = None         # set by PCMDB when it persists

    def changed(self, *trace_ids: str) -> None:
        """Call after editing a trace's fields (other than its cues) directly."""
        for tid in trace_ids:
            if tid in self.traces:
                self._scores.sync(self.traces[tid])
        if self.changes is not None:
            self.changes.traces.update(dict.fromkeys(trace_ids))

    def _changed_broadly(self) -> None:
        if self.changes is not None:
            self.changes.full = True

    # ── building the graph ────────────────────────────────────────

    def add_cue(self, label: str, kind: str, now: float) -> Cue:
        cue = self.cues.get(label)
        if cue is None:
            cue = Cue(label, kind, 0, now, now)
            self.cues[label] = cue
            self.index.setdefault(label, set())
            if self.embedder is not None and label not in self.vectors:
                vec = np.asarray(self.embedder.encode(label), dtype=np.float32)
                self.vectors[label] = vec
                self.vectors_rev += 1
                self._append_vector(label, vec)
            if self.changes is not None:
                self.changes.new_cues.add(label)
        else:
            cue.last_seen = max(cue.last_seen, now)
            if kind_rank(kind) < kind_rank(cue.kind):
                cue.kind = kind
        if self.changes is not None:
            self.changes.cues.add(label)
        return cue

    def add_trace(self, trace: Trace, kinds: dict[str, str], now: float) -> None:
        self.traces[trace.id] = trace
        for label in trace.cues:
            cue = self.add_cue(label, kinds.get(label, "keyword"), now)
            cue.df += 1
            self.index.setdefault(label, set()).add(trace.id)
            self._total_cue_entries += 1
        self._scores.add(trace)
        self.changed(trace.id)
        self.hebbian(trace.cues)

    def remove_trace(self, trace_id: str) -> Trace | None:
        trace = self.traces.pop(trace_id, None)
        if trace is None:
            return None
        self._scores.remove(trace)
        for label in trace.cues:
            cue = self.cues.get(label)
            if cue:
                cue.df = max(0, cue.df - 1)
            self.index.get(label, set()).discard(trace_id)
            self._total_cue_entries -= 1
        for other_id in list(trace.links):
            other = self.traces.get(other_id)
            if other:
                other.links.pop(trace_id, None)
        prev = self.traces.get(trace.prev) if trace.prev else None
        nxt = self.traces.get(trace.next) if trace.next else None
        if prev is not None:
            prev.next = nxt.id if nxt else None
        if nxt is not None:
            nxt.prev = prev.id if prev else None
        self.changed(trace_id, *trace.links, *(t.id for t in (prev, nxt) if t))
        return trace

    def remove_cue(self, label: str) -> None:
        self._changed_broadly()
        self._scores.drop_postings(label)
        for tid in list(self.index.get(label, ())):
            trace = self.traces.get(tid)
            if trace and label in trace.cues:
                del trace.cues[label]
                trace.order = [c for c in trace.order if c != label]
                self._scores.sync(trace)
                self._total_cue_entries -= 1
        self.index.pop(label, None)
        self.cues.pop(label, None)
        for other in self.assoc.pop(label, {}):
            self.assoc.get(other, {}).pop(label, None)
        if self.vectors.pop(label, None) is not None:
            self.vectors_rev += 1
            self._matrix = None

    def hebbian(self, cues: dict[str, float], lr: float | None = None) -> None:
        lr = self.params.hebbian_lr if lr is None else lr
        # "not" goes with everything, so linking it would only add noise.
        linkable = [(c, s) for c, s in cues.items()
                    if c not in self.cues or self.cues[c].kind != "negation"]
        top = sorted(linkable, key=lambda kv: kv[1], reverse=True)[: self.params.max_pair_cues]
        for i, (a, sa) in enumerate(top):
            for b, sb in top[i + 1:]:
                w = self.assoc.get(a, {}).get(b, 0.0)
                w += lr * sa * sb * (1.0 - w)
                if self.changes is not None:
                    self.changes.pairs.add((a, b))
                self.assoc.setdefault(a, {})[b] = w
                self.assoc.setdefault(b, {})[a] = w

    def set_association(self, a: str, b: str, weight: float) -> None:
        w = max(self.assoc.get(a, {}).get(b, 0.0), min(0.99, max(0.0, weight)))
        self.assoc.setdefault(a, {})[b] = w
        self.assoc.setdefault(b, {})[a] = w
        if self.changes is not None:
            self.changes.pairs.add((a, b))

    def rebuild_stats(self) -> None:
        """Recompute df, the index and counters from the traces (after load)."""
        for cue in self.cues.values():
            cue.df = 0
        self.index = {label: set() for label in self.cues}
        self._total_cue_entries = 0
        for trace in self.traces.values():
            for label in trace.cues:
                if label not in self.cues:
                    self.cues[label] = Cue(label, "keyword", 0, trace.created, trace.created)
                self.cues[label].df += 1
                self.index.setdefault(label, set()).add(trace.id)
                self._total_cue_entries += 1
        self._matrix = None
        self._scores = ScoreIndex()
        for trace in self.traces.values():
            self._scores.add(trace)

    # ── recall ────────────────────────────────────────────────────

    def _append_vector(self, label: str, vec: np.ndarray) -> None:
        """Add a row to the built matrix, doubling it when full, instead of rebuilding."""
        if self._matrix is None:
            return
        n = len(self._matrix_labels)
        if n == len(self._matrix):
            self._matrix = np.concatenate([self._matrix, np.zeros_like(self._matrix)])
        self._matrix[n] = vec
        self._matrix_labels.append(label)

    def _cue_matrix(self) -> tuple[list[str], np.ndarray | None]:
        if self._matrix is None and self.vectors:
            self._matrix_labels = list(self.vectors)
            self._matrix = np.stack([self.vectors[l] for l in self._matrix_labels])
        if self._matrix is None:
            return [], None
        return self._matrix_labels, self._matrix[: len(self._matrix_labels)]

    def match_cues(self, query: dict[str, float]) -> dict[str, float]:
        """Map query cues onto stored cues: exact first, then fuzzy."""
        act: dict[str, float] = {}

        def bump(label: str, value: float) -> None:
            if value > act.get(label, 0.0):
                act[label] = value

        labels, matrix = self._cue_matrix()
        for q, sal in query.items():
            if q in self.cues:
                bump(q, sal)
                continue
            found = False
            if matrix is not None and self.embedder is not None and len(q) >= self.params.min_fuzzy_len:
                vec = np.asarray(self.embedder.encode(q), dtype=np.float32)
                sims = matrix @ vec
                order = np.argsort(-sims)[: self.params.fuzzy_top]
                for idx in order:
                    sim = float(sims[idx])
                    if sim >= self.params.fuzzy_threshold:
                        bump(labels[idx], sal * sim)
                        found = True
            if not found and " " in q:
                for part in q.split():
                    if part in self.cues:
                        bump(part, sal * 0.7)
        return act

    def spread(self, initial: dict[str, float]) -> dict[str, float]:
        p = self.params
        act = dict(initial)
        frontier = dict(initial)
        for _ in range(p.hops):
            nxt: dict[str, float] = {}
            for c, a in frontier.items():
                neigh = self.assoc.get(c)
                if not neigh:
                    continue
                reach = a * p.hop_decay / (1.0 + math.log1p(len(neigh)))
                if reach <= 0.01:        # weights are at most 1, so no gain can count
                    continue
                for n, w in neigh.items():
                    gain = reach * w
                    if gain > 0.01:
                        nxt[n] = nxt.get(n, 0.0) + gain
            if not nxt:
                break
            for n, g in nxt.items():
                act[n] = min(1.0, act.get(n, 0.0) + g)
            frontier = nxt
        if len(act) > p.max_active:
            keep = sorted(act.items(), key=lambda kv: kv[1], reverse=True)[: p.max_active]
            act = dict(keep)
            for c, a in initial.items():      # query cues always stay active
                act.setdefault(c, a)
        return act

    def base_level(self, trace: Trace, now: float) -> float:
        times = trace.accesses or [trace.created]
        total = 0.0
        for t in times:
            hours = max(now - t, 60.0) / 3600.0
            total += hours ** (-self.params.decay_d)
        return math.log(total) if total > 0 else -10.0

    def prior(self, trace: Trace, now: float) -> float:
        p = self.params
        return (p.prior_weight * self.base_level(trace, now)
                + p.importance_weight * (trace.importance - 0.5)
                + 0.3 * math.log(max(1, trace.merged)))

    def score_traces(self, activation: dict[str, float], now: float,
                     within: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Log posterior (unnormalised) of every trace holding an active cue.

        Returns trace slots and their scores, best first. *within* limits the
        result to those slots.
        """
        if not self.traces or not activation:
            return np.empty(0, dtype=np.int64), np.empty(0)
        p = self.params
        lam = p.alpha / (1.0 - p.alpha)
        n = len(self.traces)
        avg_len = max(1.0, self._total_cue_entries / n)
        weights = []
        for c, a in activation.items():
            df = self.cues[c].df if c in self.cues else 0
            p_c = (df + 0.5) / (n + 1.0) / avg_len
            weights.append((c, a, lam / p_c))
        slots, ll = self._scores.log_likelihood(weights, self.index, self.traces)
        if within is not None:
            keep = np.isin(slots, within)
            slots, ll = slots[keep], ll[keep]
        scores = ll + self._scores.prior(slots, now, p)
        best = np.argsort(-scores, kind="stable")
        return slots[best], scores[best]

    def _hit(self, tid: str, prob: float, score: float, matched, via: str = "cue") -> Hit:
        t = self.traces[tid]
        top = sorted(t.cues.items(), key=lambda kv: kv[1], reverse=True)[:8]
        return Hit(tid, prob, score, t.gist, t.raw, t.kind, t.created, t.importance,
                   list(matched)[:8], [c for c, _ in top], via)

    def recall(self, query: dict[str, float], now: float, limit: int = 5,
               context: dict[str, float] | None = None, expand: bool = True) -> RecallResult:
        p = self.params
        if query:
            # The strongest query cue counts fully; the others keep their ratio.
            top = max(query.values()) or 1.0
            query = {c: v / top for c, v in query.items()}
        a0 = self.match_cues(query)
        act = self.spread(a0)
        slots, scores = self.score_traces(act, now)
        temp = max(1e-6, p.temperature)
        p_null = 1.0
        if len(slots):
            # Whether anything matches is decided by the query alone.
            top_score = max(float(scores[0]), p.null_score)
            z_null = math.exp((p.null_score - top_score) / temp)
            p_null = z_null / (z_null + float(np.exp((scores - top_score) / temp).sum()))
        if len(slots) and context:
            # Context (mood, negation) only re-ranks the memories that did match.
            for c, a in self.match_cues(context).items():
                a0[c] = max(a0.get(c, 0.0), a * p.context_weight)
            act = self.spread(a0)
            slots, scores = self.score_traces(act, now, within=slots)
        activated = sorted(act.items(), key=lambda kv: kv[1], reverse=True)
        if not len(slots):
            return RecallResult(query, activated[:20], [], 1.0)

        weights = np.exp((scores - scores[0]) / temp)
        probs = weights * ((1.0 - p_null) / weights.sum())
        hits = []
        for slot, prob, score in zip(slots[:limit].tolist(), probs[:limit].tolist(),
                                     scores[:limit].tolist()):
            tid = self._scores.ids[slot]
            cues = self.traces[tid].cues
            hits.append(self._hit(tid, prob, score, [(c, a) for c, a in activated if cues.get(c)]))

        if expand:
            seen = {h.id for h in hits}
            extra: dict[str, Hit] = {}
            for h in list(hits):
                if h.probability < 0.1:
                    continue
                t = self.traces[h.id]
                neighbours = [(oid, w, "link") for oid, w in t.links.items()]
                neighbours += [(oid, 0.4, "temporal") for oid in (t.prev, t.next) if oid]
                for oid, w, via in neighbours:
                    if oid in seen or oid not in self.traces:
                        continue
                    prob = h.probability * w * 0.5
                    if oid not in extra or prob > extra[oid].probability:
                        extra[oid] = self._hit(oid, prob, 0.0, [], via)
            hits += sorted(extra.values(), key=lambda x: x.probability, reverse=True)[: max(1, limit // 2)]

        return RecallResult(query, activated[:20], hits, p_null)

    def predict(self, query: dict[str, float], now: float, limit: int = 5,
                context: dict[str, float] | None = None) -> dict:
        """What is likely to become relevant next, given the current cues."""
        result = self.recall(query, now, limit=5, context=context, expand=False)
        scores: dict[str, float] = {}
        for h in result.hits:
            succ, depth = self.traces[h.id].next, 1
            while succ and depth <= 2 and succ in self.traces:
                scores[succ] = scores.get(succ, 0.0) + h.probability * (0.7 ** depth)
                succ, depth = self.traces[succ].next, depth + 1
            for oid, w in self.traces[h.id].links.items():
                if oid in self.traces:
                    scores[oid] = scores.get(oid, 0.0) + h.probability * w * 0.5
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:limit]
        memories = [self._hit(tid, min(1.0, s), 0.0, [], "predicted") for tid, s in ranked]
        query_labels = set(query) | set(self.match_cues(query))
        anticipated = [(c, a) for c, a in result.activated if c not in query_labels][:limit * 2]
        return {"memories": memories, "cues": anticipated, "recall": result}

    def complete(self, result: RecallResult, min_probability: float = 0.15
                 ) -> list[tuple[str, str, float, str]]:
        """Pattern completion: which cues most likely made up the recalled memory.

        Two independent sources of evidence, combined with a noisy-OR:

        * trace evidence, the cue's marginal under the recall posterior given
          that some memory matched:
              P_trace(c) = sum_m P(m | cues) * s(m, c) / (1 - P(null))
          where s(m, c) is the cue's salience in trace m;
        * associative evidence, the cue's spreading activation a(c) scaled by
          the chance that a memory matched at all:
              P_assoc(c) = a(c) * (1 - P(null))

            P(c | cues) = 1 - (1 - P_trace(c)) * (1 - P_assoc(c))

        So a cue no recalled trace holds can still be filled in when the graph
        strongly associates it with the cues, as a person fills gaps in a
        memory with what usually goes with it.

        Returns (label, kind, probability, status). Status is "cue" (given in
        the query), "supported" (in the top trace) or "inferred" (anything else).
        """
        cue_hits = [h for h in result.hits if h.via == "cue" and h.id in self.traces]
        if not cue_hits:
            return []
        matched = max(1e-9, 1.0 - result.null_probability)
        marginal: dict[str, float] = {}
        for h in cue_hits:
            for c, s in self.traces[h.id].cues.items():
                marginal[c] = marginal.get(c, 0.0) + h.probability * min(1.0, s)
        marginal = {c: min(1.0, p / matched) for c, p in marginal.items()}
        for c, a in result.activated:
            p_assoc = min(1.0, a) * matched
            marginal[c] = 1.0 - (1.0 - marginal.get(c, 0.0)) * (1.0 - p_assoc)

        given = set(result.query_cues) | set(self.match_cues(result.query_cues))
        top = self.traces[cue_hits[0].id].cues
        out = []
        for c, p in marginal.items():
            if p < min_probability and c not in given:
                continue
            status = "cue" if c in given else "supported" if c in top else "inferred"
            kind = self.cues[c].kind if c in self.cues else "keyword"
            out.append((c, kind, p, status))
        out.sort(key=lambda x: x[2], reverse=True)
        return out

    # ── maintenance (used by PCMDB consolidation) ─────────────────

    def decay_associations(self, factor: float, prune_below: float = 0.02) -> int:
        pruned = 0
        self._changed_broadly()
        for a in list(self.assoc):
            row = self.assoc[a]
            for b in list(row):
                row[b] *= factor
                if row[b] < prune_below:
                    del row[b]
                    pruned += 1
            if not row:
                del self.assoc[a]
        return pruned // 2

    @staticmethod
    def similarity(a: Trace, b: Trace) -> float:
        """Weighted Jaccard overlap of two traces' cues."""
        keys = set(a.cues) | set(b.cues)
        if not keys:
            return 0.0
        num = sum(min(a.cues.get(k, 0.0), b.cues.get(k, 0.0)) for k in keys)
        den = sum(max(a.cues.get(k, 0.0), b.cues.get(k, 0.0)) for k in keys)
        return num / den if den else 0.0

    @staticmethod
    def same_statement(a: Trace, b: Trace) -> bool:
        """True if one trace says what the other says, give or take extra detail.

        Similar cues are not enough: "allergic" / "not allergic", "room 4" /
        "room 7" and "Alice owes Bob" / "Bob owes Alice" overlap almost fully.
        An added word is an elaboration; a replaced or moved one is another fact.
        """
        if a.sig is None or a.sig != b.sig:
            return False
        short, long = sorted((a.order, b.order), key=len)
        rest = iter(long)
        return all(label in rest for label in short)

    def near_duplicates(self, threshold: float, max_pairs: int = 200) -> list[tuple[str, str, float]]:
        pairs, seen = [], set()
        for tid, trace in self.traces.items():
            if not trace.cues:
                continue
            anchor = max(trace.cues, key=lambda c: trace.cues[c] / (1 + self.cues[c].df)
                         if c in self.cues else 0)
            for oid in self.index.get(anchor, ()):
                if oid == tid or (oid, tid) in seen or oid not in self.traces:
                    continue
                seen.add((tid, oid))
                sim = self.similarity(trace, self.traces[oid])
                if sim >= threshold and self.same_statement(trace, self.traces[oid]):
                    pairs.append((tid, oid, sim))
                    if len(pairs) >= max_pairs:
                        return pairs
        return pairs

    def merge(self, keep_id: str, drop_id: str, now: float) -> None:
        keep, drop = self.traces.get(keep_id), self.traces.get(drop_id)
        if keep is None or drop is None:
            return
        kinds = {c: self.cues[c].kind for c in drop.cues if c in self.cues}
        new_cues = {c: s for c, s in drop.cues.items() if s > keep.cues.get(c, 0.0)}
        accesses = sorted(keep.accesses + drop.accesses + [drop.created])[-20:]
        links = dict(drop.links)
        merged, importance = keep.merged + drop.merged, max(keep.importance, drop.importance)
        if not keep.gist or (drop.gist and len(drop.gist) > len(keep.gist)):
            keep.gist = drop.gist
        if keep.raw is None and drop.raw:
            keep.raw = drop.raw
        if len(drop.order) > len(keep.order):
            keep.order = list(drop.order)
        self.remove_trace(drop_id)
        for c, s in new_cues.items():
            if c not in keep.cues:
                cue = self.add_cue(c, kinds.get(c, "keyword"), now)
                cue.df += 1
                self.index.setdefault(c, set()).add(keep_id)
                self._total_cue_entries += 1
            keep.cues[c] = s
            self._scores.drop_postings(c)
        keep.accesses, keep.merged, keep.importance = accesses, merged, importance
        keep.created = min(keep.created, drop.created)
        for oid, w in links.items():
            if oid != keep_id and oid in self.traces:
                keep.links[oid] = max(keep.links.get(oid, 0.0), w)
                self.traces[oid].links[keep_id] = keep.links[oid]
        self._scores.sync(keep)
        self._changed_broadly()
