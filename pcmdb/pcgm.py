"""PCGM: Probabilistic Cue Graph Memory, the research core of PCMDB.

Pure in-memory algorithms, with no I/O, locking or LLM calls:

* memories (traces) are sparse sets of weighted cues
* cues are linked by Hebbian co-occurrence weights
* recall = cue matching -> evidence per trace, shared along time links ->
  posterior over traces, with a "no memory" null hypothesis
* spreading activation finds related cues, for recall when no cue matches
  directly, for pattern completion and for prediction
* prediction = recall + temporal successors + anticipated cues

See DESIGN.md for the maths.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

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
    length_norm: float = 0.2      # BM25 b
    saturation: float = 0.6       # BM25 k1
    share_forward: float = 0.3    # evidence passed on to the memory just after
    share_back: float = 0.1       # ... and to the one just before
    spread_weight: float = 0.3    # evidence from cues reached only by association
    vector_weight: float = 5.0    # evidence per unit of text similarity (semantic embedders)
    importance_weight: float = 0.5
    recency_weight: float = 0.05  # breaks ties towards what was told last
    decay_d: float = 0.5          # ACT-R base-level decay (strength, for forgetting)
    # Logistic models of P(some memory matches), fitted on LoCoMo (see DESIGN.md):
    # (bias, weight of cue coverage) and (bias, coverage, text similarity).
    match_cues_model: tuple[float, float] = (-3.3, 8.0)
    match_text_model: tuple[float, float, float] = (-7.9, 5.8, 10.0)
    pool: int = 50                # traces that share the posterior
    temperature: float = 1.0
    hebbian_lr: float = 0.2
    max_pair_cues: int = 12       # only the strongest cues of a trace get linked
    context_weight: float = 0.3   # activation given to context cues (mood, time)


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
        self._total_cue_entries = 0
        self._scores = ScoreIndex()

    def changed(self, *trace_ids: str) -> None:
        """Call after editing a trace's fields (other than its cues) directly."""
        for tid in trace_ids:
            if tid in self.traces:
                self._scores.sync(self.traces[tid])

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
                self._append_vector(label, vec)
        else:
            cue.last_seen = max(cue.last_seen, now)
            if kind_rank(kind) < kind_rank(cue.kind):
                cue.kind = kind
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
        self._scores.drop_postings(label)
        self.changed(*self.index.get(label, ()))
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
                self.assoc.setdefault(a, {})[b] = w
                self.assoc.setdefault(b, {})[a] = w

    def set_association(self, a: str, b: str, weight: float) -> None:
        w = max(self.assoc.get(a, {}).get(b, 0.0), min(0.99, max(0.0, weight)))
        self.assoc.setdefault(a, {})[b] = w
        self.assoc.setdefault(b, {})[a] = w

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
        for trace in self.traces.values():      # again, now that every link has a slot
            self._scores.sync(trace)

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

    def information(self, label: str) -> float:
        """How much a cue tells: high for rare cues, highest for unknown ones (BM25 idf)."""
        n = len(self.traces)
        df = self.cues[label].df if label in self.cues else 0
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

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

    def strength(self, trace: Trace, now: float) -> float:
        """How well a memory is kept: recent, often used and important ones last.

        This decides what is forgotten, not what is recalled: being recalled
        often doesn't make a memory the right answer to a different question.
        """
        return (0.6 * self.base_level(trace, now) + 1.5 * (trace.importance - 0.5)
                + 0.3 * math.log(max(1, trace.merged)))

    def weakest(self, count: int, now: float, protect: float = 0.8) -> list[str]:
        """The *count* weakest traces, important ones last."""
        slots = np.fromiter(self._scores.slot.values(), dtype=np.int64)
        strength = self._scores.strength(slots, now, self.params)
        strength += 5.0 * (self._scores._importance[slots] >= protect)
        return [self._scores.ids[s] for s in slots[np.argsort(strength, kind="stable")[:count]]]

    def score_traces(self, activation: dict[str, float], context: dict[str, float], now: float,
                     vector: np.ndarray | None = None
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Scores of all traces with any evidence.

        Returns their slots and scores, then for every slot the information in
        the matched cues and the text similarity (None without text vectors).
        """
        p, index = self.params, self._scores
        mean = max(1.0, self._total_cue_entries / max(1, len(self.traces)))
        weights = [(c, a * self.information(c)) for c, a in activation.items()]
        scores, matched = index.evidence(weights, self.index, mean, p)
        similar = index.similarity(vector)
        if p.share_forward or p.share_back:
            scores = index.share_with_neighbours(scores, p.share_forward, p.share_back)
        if similar is not None:
            scores = scores + p.vector_weight * similar
        slots = np.flatnonzero(scores > 0)
        if len(slots) and context:
            # Context (mood, negation) only re-ranks memories that match anyway.
            extra, _ = index.evidence([(c, a * p.context_weight * self.information(c))
                                       for c, a in context.items()], self.index, mean, p)
            scores = scores + extra
        return slots, scores[slots] + index.prior(slots, now, p), matched, similar

    def _hit(self, tid: str, prob: float, score: float, matched, via: str = "cue") -> Hit:
        t = self.traces[tid]
        top = sorted(t.cues.items(), key=lambda kv: kv[1], reverse=True)[:8]
        return Hit(tid, prob, score, t.gist, t.raw, t.kind, t.created, t.importance,
                   list(matched)[:8], [c for c, _ in top], via)

    def recall(self, query: dict[str, float], now: float, limit: int = 5,
               context: dict[str, float] | None = None, expand: bool = True,
               vector: np.ndarray | None = None,
               accept: Callable[[Trace], bool] | None = None) -> RecallResult:
        """Posterior over memories. *vector* embeds the query text; *accept*
        limits recall to some traces (metadata filters)."""
        p = self.params
        if query:
            # The strongest query cue counts fully; the others keep their ratio.
            top = max(query.values()) or 1.0
            query = {c: v / top for c, v in query.items()}
        direct = self.match_cues(query)
        act = self.spread(direct)
        activated = sorted(act.items(), key=lambda kv: kv[1], reverse=True)
        used = direct
        if not any(self.index.get(c) for c in direct):
            # Nothing holds the cues themselves: follow their associations.
            used = {c: a * p.spread_weight for c, a in act.items()}
        ctx = self.match_cues(context) if context else {}
        slots, scores, matched, similar = self.score_traces(used, ctx, now, vector)

        # The best few share the posterior.
        size, ids = max(p.pool, limit), self._scores.ids
        if accept is not None:
            order = np.argsort(-scores, kind="stable")
            keep = []
            for i in order.tolist():
                if accept(self.traces[ids[slots[i]]]):
                    keep.append(i)
                    if len(keep) == size:
                        break
            order = np.array(keep, dtype=np.int64)
        elif len(scores) > size:
            order = np.argpartition(-scores, size)[:size]
            order = order[np.argsort(-scores[order], kind="stable")]
        else:
            order = np.argsort(-scores, kind="stable")
        slots, scores = slots[order], scores[order]
        if not len(slots):
            return RecallResult(query, activated[:20], [], 1.0)

        p_match = self._match_probability(query, float(matched[slots].max()),
                                          None if similar is None else float(similar[slots].max()))
        weights = np.exp((scores - scores[0]) / max(1e-6, p.temperature))
        probs = weights * (p_match / weights.sum())
        hits = []
        for slot, prob, score in zip(slots[:limit].tolist(), probs[:limit].tolist(),
                                     scores[:limit].tolist()):
            cues = self.traces[ids[slot]].cues
            own = [(c, a) for c, a in activated if c in cues and c in used]
            via = "cue" if own else "temporal" if similar is None or similar[slot] < 0.3 else "meaning"
            hits.append(self._hit(ids[slot], prob, score, own, via))

        if expand:
            seen = {h.id for h in hits}
            extra: dict[str, Hit] = {}
            for h in list(hits):
                if h.probability < 0.1:
                    continue
                t = self.traces[h.id]
                neighbours = [(oid, w, "link") for oid, w in t.links.items()]
                for oid, w, via in neighbours:
                    if (oid in seen or oid not in self.traces
                            or (accept is not None and not accept(self.traces[oid]))):
                        continue
                    prob = h.probability * w * 0.5
                    if oid not in extra or prob > extra[oid].probability:
                        extra[oid] = self._hit(oid, prob, 0.0, [], via)
            hits += sorted(extra.values(), key=lambda x: x.probability, reverse=True)[: max(1, limit // 2)]

        return RecallResult(query, activated[:20], hits, 1.0 - p_match)

    def _match_probability(self, query: dict[str, float], matched: float,
                           similar: float | None) -> float:
        """P(some memory matches): how much of the query's information the best
        memory accounts for. A share, so it doesn't drift as the store grows."""
        p = self.params
        total = sum(a * self.information(c) for c, a in query.items())
        coverage = min(1.0, matched / total) if total > 0 else 0.0
        if similar is None:
            bias, weight = p.match_cues_model
            x = bias + weight * coverage
        else:
            bias, weight, text_weight = p.match_text_model
            x = bias + weight * coverage + text_weight * similar
        return 1.0 / (1.0 + math.exp(-x))

    def predict(self, query: dict[str, float], now: float, limit: int = 5,
                context: dict[str, float] | None = None,
                vector: np.ndarray | None = None) -> dict:
        """What is likely to become relevant next, given the current cues."""
        result = self.recall(query, now, limit=5, context=context, expand=False, vector=vector)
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
        cue_hits = [h for h in result.hits if h.via != "link" and h.id in self.traces]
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
        if factor >= 1.0:
            return 0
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
        # The same statement has the same signature, so only compare within those.
        groups: dict[str, set[str]] = {}
        for tid, trace in self.traces.items():
            if trace.cues and trace.sig is not None:
                groups.setdefault(trace.sig, set()).add(tid)
        pairs, seen = [], set()
        for group in groups.values():
            if len(group) < 2:
                continue
            for tid in group:
                trace = self.traces[tid]
                anchor = max(trace.cues, key=lambda c: trace.cues[c] / (1 + self.cues[c].df))
                for oid in group & self.index.get(anchor, set()):
                    if oid == tid or (oid, tid) in seen:
                        continue
                    seen.add((tid, oid))
                    other = self.traces[oid]
                    if self.same_statement(trace, other):
                        sim = self.similarity(trace, other)
                        if sim >= threshold:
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
        if keep.vec is None:
            keep.vec = drop.vec
        keep.stated = max(keep.stated or keep.created, drop.stated or drop.created)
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
        self.changed(keep_id, *links)
