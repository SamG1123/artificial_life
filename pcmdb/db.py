"""PCMDB: the database layer around the PCGM core.

    db = PCMDB("memory_store/pcmdb")            # or PCMDB(None) for in-memory
    mid = db.store("Had pizza with Alice at Luigi's on Friday", importance=0.6)
    db.recall("that dinner with Alice")          # -> probabilities over memories
    db.recall("pizza", reconstruct_memory=True)   # -> + pattern-completed memory
    db.associate("alice", "bob", weight=0.8)
    db.predict("Friday evening")
    db.consolidate()                             # decay, merge, strip text, forget
    db.forget_cue("alice")
    db.mql('RECALL "dinner with alice" LIMIT 3')

Thread-safe; persisted as JSON + .npz, written atomically and throttled.
"""

from __future__ import annotations

import atexit
import json
import os
import threading
import time
import uuid
from typing import Callable, Iterable

import numpy as np

from .embed import HashEmbedder, default_threshold
from .extract import CueExtractor, make_gist, normalize_label, time_cues, valence_of
from .pcgm import CueGraph, PCGMParams
from .reconstruct import humanize_age, reconstruct
from .types import Cue, Trace

DAY = 86400.0
FORMAT_VERSION = 1


class PCMDB:
    def __init__(
        self,
        path: str | None = None,
        *,
        embedder=None,
        extractor: Callable[[str], dict] | None = None,
        params: PCGMParams | None = None,
        raw_ttl: float = 7 * DAY,          # 0 = pure PCGM: never keep the text
        keep_gist: bool = True,
        autosave_seconds: float = 5.0,
        max_traces: int = 20000,
        session_gap: float = 1800.0,       # traces closer than this are linked in time
        dedupe_window: float = 600.0,
        dedupe_threshold: float = 0.9,
        merge_threshold: float = 0.85,
        forget_threshold: float = -2.0,
        min_forget_age: float = DAY,
        assoc_half_life: float = 14 * DAY,
        reinforce_threshold: float = 0.5,
    ):
        self.path = path
        self.embedder = embedder or HashEmbedder()
        params = params or PCGMParams(fuzzy_threshold=default_threshold(self.embedder))
        self.graph = CueGraph(self.embedder, params)
        self.extractor = extractor or CueExtractor()
        self.raw_ttl = raw_ttl
        self.keep_gist = keep_gist
        self.autosave_seconds = autosave_seconds
        self.max_traces = max_traces
        self.session_gap = session_gap
        self.dedupe_window = dedupe_window
        self.dedupe_threshold = dedupe_threshold
        self.merge_threshold = merge_threshold
        self.forget_threshold = forget_threshold
        self.min_forget_age = min_forget_age
        self.assoc_half_life = assoc_half_life
        self.reinforce_threshold = reinforce_threshold

        self._lock = threading.RLock()
        self._last_id: str | None = None
        self._last_consolidation: float | None = None
        self._dirty = False
        self._last_save = 0.0

        if path:
            os.makedirs(path, exist_ok=True)
            self._load()
            atexit.register(self.flush)

    # ── helpers ───────────────────────────────────────────────────

    def _cues_from(self, text: str, extra: Iterable[str] | dict | None,
                   context: dict | None, ts: float, add_time: bool) -> dict[str, tuple[str, float]]:
        cues = dict(self.extractor(text or ""))
        if isinstance(extra, dict):
            for label, sal in extra.items():
                n = normalize_label(label)
                if n:
                    cues[n] = ("tag", float(sal))
        elif extra:
            for label in extra:
                n = normalize_label(label)
                if n:
                    cues[n] = ("tag", 0.8)
        for label, (kind, sal) in self._context_cues(context).items():
            if label not in cues or cues[label][1] < sal:
                cues[label] = (kind, sal)
        if add_time:
            for label, ks in time_cues(ts).items():
                cues.setdefault(label, ks)
        return cues

    @staticmethod
    def _context_cues(context: dict | None, salience: float = 0.4) -> dict[str, tuple[str, float]]:
        out: dict[str, tuple[str, float]] = {}
        for key, value in (context or {}).items():
            values = value if isinstance(value, (list, tuple, set)) else [value]
            for v in values:
                if v is None or v == "":
                    continue
                label = normalize_label(str(v))
                if label:
                    out[label] = ("emotion" if key in ("emotion", "mood") else "tag", salience)
        return out

    def _touch(self) -> None:
        self._dirty = True
        if self.path and time.time() - self._last_save >= self.autosave_seconds:
            self._save()

    # ── STORE ─────────────────────────────────────────────────────

    def store(self, text: str, *, importance: float = 0.5, kind: str = "event",
              cues: Iterable[str] | dict | None = None, context: dict | None = None,
              meta: dict | None = None, gist: str | None = None,
              keep_raw: bool | None = None, now: float | None = None,
              add_time_cues: bool = True) -> str | None:
        """Store an experience. Returns its trace id (or the id of the recent
        near-duplicate it reinforced), or None if no cues could be found."""
        now = time.time() if now is None else now
        extracted = self._cues_from(text, cues, context, now, add_time_cues)
        if not any(k != "time" for k, _ in extracted.values()):
            return None
        trace_cues = {label: sal for label, (_, sal) in extracted.items()}
        kinds = {label: k for label, (k, _) in extracted.items()}
        importance = max(0.0, min(1.0, importance))

        with self._lock:
            probe = Trace("probe", trace_cues, now)
            for tid in reversed(list(self.graph.traces)[-20:]):
                old = self.graph.traces[tid]
                if now - old.created > self.dedupe_window:
                    break
                if CueGraph.similarity(probe, old) >= self.dedupe_threshold:
                    old.accesses = (old.accesses + [now])[-20:]
                    old.importance = max(old.importance, importance)
                    self._touch()
                    return tid

            keep = (self.raw_ttl > 0) if keep_raw is None else keep_raw
            trace = Trace(
                id="m_" + uuid.uuid4().hex[:12], cues=trace_cues, created=now,
                gist=(gist or make_gist(text)) if self.keep_gist else "",
                raw=(text if keep and text else None), kind=kind,
                importance=importance, valence=valence_of(extracted),
                accesses=[now], meta=dict(meta or {}),
            )
            last = self.graph.traces.get(self._last_id) if self._last_id else None
            if last is not None and now - last.created <= self.session_gap:
                trace.prev, last.next = last.id, trace.id
            self.graph.add_trace(trace, kinds, now)
            self._last_id = trace.id
            if len(self.graph.traces) > self.max_traces:
                self._evict(len(self.graph.traces) - self.max_traces, now)
            self._touch()
            return trace.id

    # ── RECALL ────────────────────────────────────────────────────

    def recall(self, query: str, *, limit: int = 5, context: dict | None = None,
               reconstruct_memory: bool = False, reinforce: bool = True,
               now: float | None = None, as_dict: bool = True):
        now = time.time() if now is None else now
        q = {label: sal for label, (_, sal) in self.extractor(query or "").items()}
        ctx = {label: sal for label, (_, sal) in self._context_cues(context, 1.0).items()}
        with self._lock:
            result = self.graph.recall(q, now, limit=limit, context=ctx)
            if reinforce:
                touched = False
                for h in result.hits:
                    if h.via == "cue" and h.probability >= self.reinforce_threshold:
                        t = self.graph.traces[h.id]
                        t.accesses = (t.accesses + [now])[-20:]
                        touched = True
                if touched:
                    self._touch()
        if not as_dict:
            return result
        out = result.to_dict()
        if reconstruct_memory:
            with self._lock:
                out["reconstruction"] = reconstruct(result, self.graph)
        return out

    def context_text(self, query: str, *, limit: int = 4, context: dict | None = None,
                        min_probability: float = 0.05, now: float | None = None) -> str:
        """Short text block of memories cued by *query*, for any consumer (a prompt, a UI)."""
        now = time.time() if now is None else now
        try:
            result = self.recall(query, limit=limit, context=context, now=now, as_dict=False)
        except Exception:
            return ""
        lines = []
        for h in result.hits:
            if h.probability < (min_probability if h.via == "cue" else max(min_probability, 0.15)):
                continue
            body = (h.raw or h.gist or "cues: " + ", ".join(h.cues[:6])).replace("\n", " ")
            lines.append(f"- (p={h.probability:.2f}, {humanize_age(h.created, now)}, {h.kind}"
                         f"{', via ' + h.via if h.via != 'cue' else ''}) {body[:220]}")
        return "\n".join(lines)

    # ── ASSOCIATE ─────────────────────────────────────────────────

    def associate(self, a: str, b: str, weight: float = 0.7, relation: str | None = None) -> bool:
        """Link two memories (trace ids) or two concepts (cue labels)."""
        now = time.time()
        with self._lock:
            ta, tb = self.graph.traces.get(a), self.graph.traces.get(b)
            if ta is not None and tb is not None:
                w = max(ta.links.get(b, 0.0), min(1.0, max(0.0, weight)))
                ta.links[b] = tb.links[a] = w
                if relation:
                    ta.meta.setdefault("relations", {})[b] = relation
            else:
                la, lb = normalize_label(a), normalize_label(b)
                if not la or not lb or la == lb:
                    return False
                self.graph.add_cue(la, "entity", now)
                self.graph.add_cue(lb, "entity", now)
                self.graph.set_association(la, lb, weight)
            self._touch()
            return True

    # ── PREDICT ───────────────────────────────────────────────────

    def predict(self, text: str, *, limit: int = 5, context: dict | None = None,
                now: float | None = None) -> dict:
        now = time.time() if now is None else now
        q = {label: sal for label, (_, sal) in self.extractor(text or "").items()}
        ctx = {label: sal for label, (_, sal) in self._context_cues(context, 1.0).items()}
        with self._lock:
            pred = self.graph.predict(q, now, limit=limit, context=ctx)
        return {"memories": [h.to_dict() for h in pred["memories"]],
                "cues": [[c, round(a, 3)] for c, a in pred["cues"]],
                "matched_now": [h.to_dict() for h in pred["recall"].hits[:3]]}

    # ── CONSOLIDATE ───────────────────────────────────────────────

    def consolidate(self, now: float | None = None) -> dict:
        """Sleep-time maintenance. Safe to call often; work scales with time passed."""
        now = time.time() if now is None else now
        with self._lock:
            g = self.graph
            stats = {"traces_before": len(g.traces)}
            elapsed = 0.0 if self._last_consolidation is None else max(0.0, now - self._last_consolidation)
            factor = 0.5 ** (elapsed / self.assoc_half_life) if self.assoc_half_life > 0 else 1.0
            stats["associations_pruned"] = g.decay_associations(factor)

            stripped = 0
            for t in g.traces.values():
                if t.raw is not None and now - t.created > self.raw_ttl:
                    if self.keep_gist and not t.gist:
                        t.gist = make_gist(t.raw)
                    t.raw = None
                    stripped += 1
            stats["text_dropped"] = stripped

            merged = 0
            for a, b, _ in g.near_duplicates(self.merge_threshold):
                if a in g.traces and b in g.traces:
                    keep, drop = sorted((a, b), key=lambda i: g.prior(g.traces[i], now), reverse=True)
                    g.merge(keep, drop, now)
                    if self._last_id == drop:
                        self._last_id = keep
                    merged += 1
            stats["merged"] = merged

            forgotten = 0
            for tid in list(g.traces):
                t = g.traces[tid]
                if (now - t.created > self.min_forget_age and t.importance < 0.8
                        and g.prior(t, now) < self.forget_threshold):
                    g.remove_trace(tid)
                    forgotten += 1
            stats["forgotten"] = forgotten

            orphans = [c for c, cue in g.cues.items() if cue.df == 0 and not g.assoc.get(c)]
            for c in orphans:
                g.remove_cue(c)
            stats["cues_pruned"] = len(orphans)

            if self._last_id not in g.traces:
                self._last_id = None
            self._last_consolidation = now
            stats["traces_after"] = len(g.traces)
            self._dirty = True
            if self.path:
                self._save()
            return stats

    def _evict(self, count: int, now: float) -> None:
        ranked = sorted(self.graph.traces.values(),
                        key=lambda t: self.graph.prior(t, now) + (5 if t.importance >= 0.8 else 0))
        for t in ranked[:count]:
            self.graph.remove_trace(t.id)

    # ── FORGET ────────────────────────────────────────────────────

    def forget(self, trace_id: str) -> bool:
        with self._lock:
            ok = self.graph.remove_trace(trace_id) is not None
            if ok:
                if self._last_id == trace_id:
                    self._last_id = None
                self._touch()
            return ok

    def forget_cue(self, label: str, drop_traces: bool = True) -> int:
        """Forget a concept. With drop_traces, every memory containing it goes too."""
        label = normalize_label(label)
        with self._lock:
            if label not in self.graph.cues:
                return 0
            ids = list(self.graph.index.get(label, ()))
            if drop_traces:
                for tid in ids:
                    self.graph.remove_trace(tid)
                if self._last_id in ids:
                    self._last_id = None
            self.graph.remove_cue(label)
            self._touch()
            return len(ids)

    def forget_weak(self, threshold: float | None = None, now: float | None = None) -> int:
        now = time.time() if now is None else now
        threshold = self.forget_threshold if threshold is None else threshold
        with self._lock:
            weak = [tid for tid, t in self.graph.traces.items()
                    if self.graph.prior(t, now) < threshold]
            for tid in weak:
                self.graph.remove_trace(tid)
            if weak:
                self._touch()
            return len(weak)

    # ── inspection ────────────────────────────────────────────────

    def get(self, trace_id: str) -> dict | None:
        with self._lock:
            t = self.graph.traces.get(trace_id)
            return t.to_dict() if t else None

    def strength(self, trace_id: str, now: float | None = None) -> float | None:
        t = self.graph.traces.get(trace_id)
        return None if t is None else self.graph.prior(t, time.time() if now is None else now)

    def stats(self) -> dict:
        with self._lock:
            g = self.graph
            edges = sum(len(r) for r in g.assoc.values()) // 2
            with_text = sum(1 for t in g.traces.values() if t.raw)
            return {"traces": len(g.traces), "cues": len(g.cues), "associations": edges,
                    "traces_with_text": with_text,
                    "cue_only_traces": len(g.traces) - with_text,
                    "embedder": getattr(self.embedder, "backend", type(self.embedder).__name__),
                    "path": self.path}

    def mql(self, query: str) -> dict:
        from .mql import execute
        return execute(self, query)

    # ── persistence ───────────────────────────────────────────────

    def flush(self) -> None:
        with self._lock:
            if self.path and self._dirty:
                self._save()

    def _files(self) -> tuple[str, str]:
        return os.path.join(self.path, "pcmdb.json"), os.path.join(self.path, "cue_vectors.npz")

    def _save(self) -> None:
        main_file, vec_file = self._files()
        g = self.graph
        assoc = {a: {b: round(w, 5) for b, w in row.items() if a < b} for a, row in g.assoc.items()}
        doc = {
            "version": FORMAT_VERSION,
            "embedder": getattr(self.embedder, "backend", type(self.embedder).__name__),
            "state": {"last_id": self._last_id, "last_consolidation": self._last_consolidation},
            "cues": [c.to_dict() for c in g.cues.values()],
            "traces": [t.to_dict() for t in g.traces.values()],
            "assoc": {a: row for a, row in assoc.items() if row},
        }
        try:
            _atomic_write(main_file, json.dumps(doc, ensure_ascii=False).encode("utf-8"))
            if g.vectors:
                labels = list(g.vectors)
                tmp = vec_file + ".tmp.npz"
                np.savez_compressed(tmp, labels=np.array(labels, dtype=str),
                                    vectors=np.stack([g.vectors[l] for l in labels]))
                _replace(tmp, vec_file)
            self._dirty = False
            self._last_save = time.time()
        except OSError:
            self._last_save = time.time()   # retry on the next throttle window

    def _load(self) -> None:
        main_file, vec_file = self._files()
        if not os.path.exists(main_file):
            return
        try:
            with open(main_file, "r", encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, json.JSONDecodeError):
            return
        g = self.graph
        g.cues = {d["label"]: Cue.from_dict(d) for d in doc.get("cues", [])}
        g.traces = {d["id"]: Trace.from_dict(d) for d in doc.get("traces", [])}
        g.assoc = {}
        for a, row in doc.get("assoc", {}).items():
            for b, w in row.items():
                g.assoc.setdefault(a, {})[b] = float(w)
                g.assoc.setdefault(b, {})[a] = float(w)
        state = doc.get("state", {})
        self._last_id = state.get("last_id")
        self._last_consolidation = state.get("last_consolidation")
        g.rebuild_stats()

        same_embedder = doc.get("embedder") == getattr(self.embedder, "backend", type(self.embedder).__name__)
        if same_embedder and os.path.exists(vec_file):
            try:
                data = np.load(vec_file)
                g.vectors = {str(l): v.astype(np.float32) for l, v in zip(data["labels"], data["vectors"])}
            except Exception:
                g.vectors = {}
        missing = [l for l in g.cues if l not in g.vectors]
        for label in missing:
            g.vectors[label] = np.asarray(self.embedder.encode(label), dtype=np.float32)
        for label in [l for l in g.vectors if l not in g.cues]:
            del g.vectors[label]
        g._matrix = None
        self._last_save = time.time()


def _replace(src: str, dst: str) -> None:
    for attempt in range(3):
        try:
            os.replace(src, dst)
            return
        except PermissionError:      # OneDrive / antivirus can hold the file briefly
            if attempt == 2:
                raise
            time.sleep(0.05)


def _atomic_write(path: str, data: bytes) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    _replace(tmp, path)
