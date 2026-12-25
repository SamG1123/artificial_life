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

Thread-safe; persisted as a JSON snapshot + .npz + an append-only change log.
One process at a time can write to a directory (PCMDBLocked otherwise);
others can open it with read_only=True. close() releases it.
"""

from __future__ import annotations

import atexit
import base64
import json
import logging
import os
import threading
import time
import uuid
from typing import Callable, Iterable

import numpy as np

from .embed import HashEmbedder, default_threshold
from .extract import (NEGATION, STOPWORDS, CueExtractor, make_gist, mentions,
                      normalize_label, statement_shape, time_cues, valence_of)
from .lock import PCMDBReadOnly, StoreLock
from .pcgm import Changes, CueGraph, PCGMParams
from .reconstruct import humanize_age, reconstruct
from .types import Cue, Trace

log = logging.getLogger("pcmdb")

DAY = 86400.0
FORMAT_VERSION = 2
LOG_LIMIT = 4_000_000        # bytes of log always allowed before a new snapshot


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
        read_only: bool = False,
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
        self._generation: str | None = None   # snapshot the log belongs to; None = write one
        self._snapshot_size = 0
        self._log_size = 0
        self._saved_vectors_rev = -1
        self._refresh_backup = False
        self.read_only = read_only
        self._closed = False
        self._store_lock: StoreLock | None = None

        if path and read_only:
            self._load()
        elif path:
            os.makedirs(path, exist_ok=True)
            self._store_lock = StoreLock(path)
            try:
                self._load()
            except BaseException:
                self._store_lock.release()
                raise
            self.graph.changes = self.graph.changes or Changes()
            atexit.register(self.close)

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

    def _query_cues(self, text: str, context: dict | None) -> tuple[dict, dict]:
        """Split a query into cues that must match and context that only re-ranks."""
        q = {label: sal for label, (_, sal) in self.extractor(text or "").items()}
        ctx = {label: sal for label, (_, sal) in self._context_cues(context, 1.0).items()}
        if not (text or "").strip():
            return ctx, {}               # asked by context alone ("what felt joyful?")
        if NEGATION in q:
            ctx[NEGATION] = 1.0
            del q[NEGATION]
        return q, ctx

    def _check_writable(self) -> None:
        if self.read_only or self._closed:
            raise PCMDBReadOnly("this PCMDB is " + ("closed" if self._closed else "read-only"))

    def _touch(self) -> None:
        self._dirty = True
        if self.path and time.time() - self._last_save >= self.autosave_seconds:
            self._save()

    def _erase(self) -> None:
        """Save right after an explicit FORGET, and purge it from the backup too."""
        self._dirty = self._refresh_backup = True
        if self.path:
            self._save(snapshot=True)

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
        if not any(k not in ("time", "negation") for k, _ in extracted.values()):
            return None
        trace_cues = {label: sal for label, (_, sal) in extracted.items()}
        kinds = {label: k for label, (k, _) in extracted.items()}
        importance = max(0.0, min(1.0, importance))
        order, sig = statement_shape(text, trace_cues, [normalize_label(c) for c in cues or ()])

        with self._lock:
            self._check_writable()
            probe = Trace("probe", trace_cues, now, order=order, sig=sig)
            for tid in reversed(list(self.graph.traces)[-20:]):
                old = self.graph.traces[tid]
                if now - old.created > self.dedupe_window:
                    break
                if (CueGraph.similarity(probe, old) >= self.dedupe_threshold
                        and CueGraph.same_statement(probe, old)):
                    old.accesses = (old.accesses + [now])[-20:]
                    old.importance = max(old.importance, importance)
                    self.graph.changed(tid)
                    self._touch()
                    return tid

            keep = (self.raw_ttl > 0) if keep_raw is None else keep_raw
            trace = Trace(
                id="m_" + uuid.uuid4().hex[:12], cues=trace_cues, created=now,
                gist=(gist or make_gist(text)) if self.keep_gist else "",
                raw=(text if keep and text else None), kind=kind,
                importance=importance, valence=valence_of(extracted),
                accesses=[now], meta=_json_safe(meta or {}),
                order=order, sig=sig,
            )
            last = self.graph.traces.get(self._last_id) if self._last_id else None
            if last is not None and now - last.created <= self.session_gap:
                trace.prev, last.next = last.id, trace.id
                self.graph.changed(last.id)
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
        q, ctx = self._query_cues(query, context)
        with self._lock:
            result = self.graph.recall(q, now, limit=limit, context=ctx)
            if reinforce and not (self.read_only or self._closed):
                touched = False
                for h in result.hits:
                    if h.via == "cue" and h.probability >= self.reinforce_threshold:
                        t = self.graph.traces[h.id]
                        t.accesses = (t.accesses + [now])[-20:]
                        self.graph.changed(h.id)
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
            self._check_writable()
            ta, tb = self.graph.traces.get(a), self.graph.traces.get(b)
            if ta is not None and tb is not None:
                w = max(ta.links.get(b, 0.0), min(1.0, max(0.0, weight)))
                ta.links[b] = tb.links[a] = w
                if relation:
                    ta.meta.setdefault("relations", {})[b] = str(relation)
                self.graph.changed(a, b)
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
        q, ctx = self._query_cues(text, context)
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
            self._check_writable()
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
                self._save(snapshot=True)
            return stats

    def _evict(self, count: int, now: float) -> None:
        ranked = sorted(self.graph.traces.values(),
                        key=lambda t: self.graph.prior(t, now) + (5 if t.importance >= 0.8 else 0))
        for t in ranked[:count]:
            self.graph.remove_trace(t.id)

    # ── FORGET ────────────────────────────────────────────────────

    def forget(self, trace_id: str) -> bool:
        with self._lock:
            self._check_writable()
            ok = self.graph.remove_trace(trace_id) is not None
            if ok:
                if self._last_id == trace_id:
                    self._last_id = None
                self._erase()
            return ok

    def forget_cue(self, label: str, drop_traces: bool = True) -> int:
        """Forget a concept. With drop_traces, every memory mentioning it goes too;
        without, those memories stay but lose the cue and any text that names it.

        The stored text is searched as well, because long texts have words that
        didn't make it into the cue set. Returns how many memories were affected."""
        phrase, label = label, normalize_label(label)
        g = self.graph
        with self._lock:
            self._check_writable()
            if not label or label == NEGATION:
                return 0
            # "will" or "it" would match nearly every text: exact cue only.
            search = not all(w in STOPWORDS for w in phrase.lower().split())

            def named(text: str | None) -> bool:
                return bool(search and text and mentions(text, phrase))

            labels = [c for c in g.cues if c == label or named(c)]
            ids = {tid for c in labels for tid in g.index.get(c, ())}
            ids |= {tid for tid, t in g.traces.items()
                    if named(t.raw) or named(t.gist) or (t.meta and named(_flat(t.meta)))}
            if not labels and not ids:
                return 0
            for tid in ids:
                if drop_traces:
                    g.remove_trace(tid)
                    continue
                t = g.traces[tid]
                t.raw = None if named(t.raw) else t.raw
                t.gist = "" if named(t.gist) else t.gist
                t.meta = {k: v for k, v in t.meta.items() if not named(_flat({k: v}))}
            if self._last_id not in g.traces:
                self._last_id = None
            for c in labels:
                g.remove_cue(c)
            self._erase()
            return len(ids)

    def forget_weak(self, threshold: float | None = None, now: float | None = None) -> int:
        now = time.time() if now is None else now
        threshold = self.forget_threshold if threshold is None else threshold
        with self._lock:
            self._check_writable()
            weak = [tid for tid, t in self.graph.traces.items()
                    if self.graph.prior(t, now) < threshold]
            for tid in weak:
                self.graph.remove_trace(tid)
            if weak:
                self._erase()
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
                    "embedder": self._embedder_name(),
                    "path": self.path}

    def mql(self, query: str) -> dict:
        from .mql import execute
        return execute(self, query)

    # ── persistence ───────────────────────────────────────────────

    def flush(self) -> None:
        with self._lock:
            if self.path and self._dirty:
                self._save()

    def close(self) -> None:
        """Save and let another process open the store. Later writes raise PCMDBReadOnly."""
        with self._lock:
            if self._closed:
                return
            try:
                self.flush()
            finally:
                self._closed = True
                atexit.unregister(self.close)
                if self._store_lock is not None:
                    self._store_lock.release()

    def __enter__(self) -> "PCMDB":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _log_file(self) -> str:
        return os.path.join(self.path, "pcmdb.log")

    def _files(self) -> tuple[str, str]:
        return os.path.join(self.path, "pcmdb.json"), os.path.join(self.path, "cue_vectors.npz")

    def _state(self) -> dict:
        return {"last_id": self._last_id, "last_consolidation": self._last_consolidation}

    def _save(self, snapshot: bool = False) -> None:
        """Append what changed to the log, or fold everything into a new snapshot
        when asked to, when the change is broad, or when the log outgrows it."""
        if self.read_only or self._closed:
            return
        try:
            if (snapshot or self._generation is None or self.graph.changes.full
                    or self._log_size > max(LOG_LIMIT, self._snapshot_size)):
                self._write_snapshot()
            else:
                self._append_log()
            self.graph.changes = Changes()
            self._dirty = False
        except OSError as e:         # stays dirty: retried on the next throttle window
            self._generation = None  # the log may end mid-line, so start a new one
            log.warning("could not save PCMDB at %s: %s", self.path, e)
        self._last_save = time.time()

    def _append_log(self) -> None:
        """One line per save, holding the new state (not the operation) of each
        changed item, so replaying it gives exactly what was in memory."""
        g, ch = self.graph, self.graph.changes
        entry = {
            "generation": self._generation, "state": self._state(),
            "traces": [g.traces[t].to_dict() for t in ch.traces if t in g.traces],
            "removed": [t for t in ch.traces if t not in g.traces],
            "cues": [g.cues[c].to_dict() for c in ch.cues if c in g.cues],
            "assoc": [[a, b, round(g.assoc[a][b], 5)] for a, b in ch.pairs],
        }
        if not getattr(self.embedder, "cheap", False):
            entry["vectors"] = {c: base64.b64encode(g.vectors[c].astype("<f4").tobytes()).decode()
                                for c in ch.new_cues if c in g.vectors}
        line = json.dumps(entry, ensure_ascii=False).encode("utf-8") + b"\n"
        with open(self._log_file(), "ab") as f:
            f.write(line)
        self._log_size += len(line)

    def _write_snapshot(self) -> None:
        main_file, vec_file = self._files()
        g = self.graph
        assoc = {a: {b: round(w, 5) for b, w in row.items() if a < b} for a, row in g.assoc.items()}
        # Log lines name the snapshot they extend. If a crash leaves an old log
        # next to a new snapshot, its lines no longer match and are ignored.
        generation = uuid.uuid4().hex
        doc = {
            "version": FORMAT_VERSION,
            "generation": generation,
            "embedder": self._embedder_name(),
            "state": self._state(),
            "cues": [c.to_dict() for c in g.cues.values()],
            "traces": [t.to_dict() for t in g.traces.values()],
            "assoc": {a: row for a, row in assoc.items() if row},
        }
        data = json.dumps(doc, ensure_ascii=False).encode("utf-8")
        _atomic_write(main_file, data)
        if os.path.exists(self._log_file()):
            with open(self._log_file(), "wb"):
                pass                 # emptied: the snapshot has it all
        if self._saved_vectors_rev != g.vectors_rev:
            self._save_vectors(vec_file)
            self._saved_vectors_rev = g.vectors_rev
        if self._refresh_backup:
            _copy(main_file, main_file + ".bak")
            self._refresh_backup = False
        self._generation, self._snapshot_size, self._log_size = generation, len(data), 0

    def _save_vectors(self, vec_file: str) -> None:
        g = self.graph
        if not g.vectors:
            if os.path.exists(vec_file):
                os.remove(vec_file)
            return
        labels = list(g.vectors)
        tmp = vec_file + ".tmp.npz"
        np.savez_compressed(tmp, labels=np.array(labels, dtype=str),
                            vectors=np.stack([g.vectors[l] for l in labels]))
        _replace(tmp, vec_file)

    def _embedder_name(self) -> str:
        return getattr(self.embedder, "backend", type(self.embedder).__name__)

    def _load(self) -> None:
        """Load the store. A damaged file is set aside, never overwritten, and
        the backup from the last good start is used. A file that can't be read
        at all (OSError) raises: starting empty would wipe it on the next save."""
        main_file, vec_file = self._files()
        if not os.path.exists(main_file):
            return
        backup = main_file + ".bak"
        try:
            doc = _read_doc(main_file)
        except _DAMAGED as e:
            doc = None
            if os.path.exists(backup):
                try:
                    doc = _read_doc(backup)
                except _DAMAGED:
                    pass
            source = "the last backup" if doc else "an empty memory"
            if self.read_only:
                log.warning("%s is damaged (%s); reading %s", main_file, e, source)
            else:
                aside = f"{main_file}.corrupt-{time.time_ns()}"
                _replace(main_file, aside)
                log.warning("%s was damaged (%s); kept as %s, continuing from %s",
                            main_file, e, aside, source)
                self._dirty = True
            if doc is None:
                return
        else:
            if not self.read_only:
                try:
                    _copy(main_file, backup)
                except OSError as e:
                    log.warning("could not back up %s: %s", main_file, e)

        intact, vectors = self._replay_log(doc)
        g = self.graph
        g.cues, g.traces, g.assoc = doc["cues"], doc["traces"], doc["assoc"]
        self._last_id = doc["state"].get("last_id")
        self._last_consolidation = doc["state"].get("last_consolidation")
        g.rebuild_stats()

        if doc["embedder"] == self._embedder_name() and os.path.exists(vec_file):
            try:
                with np.load(vec_file) as data:
                    g.vectors = {str(l): v.astype(np.float32)
                                 for l, v in zip(data["labels"], data["vectors"])}
            except Exception:
                g.vectors = {}
        on_disk = set(g.vectors)
        if doc["embedder"] == self._embedder_name():
            g.vectors.update({c: v for c, v in vectors.items() if c in g.cues})
        for label in g.cues:
            if label not in g.vectors:
                g.vectors[label] = np.asarray(self.embedder.encode(label), dtype=np.float32)
        for label in on_disk - set(g.cues):
            del g.vectors[label]
        g._matrix = None
        self._saved_vectors_rev = g.vectors_rev if on_disk == set(g.vectors) else -1
        self._snapshot_size = os.path.getsize(main_file) if os.path.exists(main_file) else 0
        if intact and not self._dirty:
            self._generation = doc["generation"]     # else the next save is a snapshot
        else:
            self._dirty = True
        self._last_save = time.time()

    def _replay_log(self, doc: dict) -> tuple[bool, dict[str, np.ndarray]]:
        """Apply the logged changes to a loaded snapshot. Returns whether the
        whole log could be used, and the cue vectors it held."""
        path, vectors = self._log_file(), {}
        if not os.path.exists(path):
            return True, vectors
        with open(path, "rb") as f:
            data = f.read()
        self._log_size = len(data)
        lines = data.split(b"\n")
        torn = lines.pop()               # b"" unless a crash cut the last line short
        for i, line in enumerate(lines):
            try:
                entry = json.loads(line)
                if entry["generation"] != doc["generation"]:
                    # Left over from an older snapshot, unless a backup is in use.
                    if self._dirty and not self.read_only:
                        _copy(path, f"{path}.corrupt-{time.time_ns()}")
                    return False, vectors
                traces = [Trace.from_dict(d) for d in entry["traces"]]
                cues = [Cue.from_dict(d) for d in entry["cues"]]
                pairs = [(a, b, float(w)) for a, b, w in entry["assoc"]]
                removed, state = list(entry["removed"]), dict(entry["state"])
                new_vectors = {c: np.frombuffer(base64.b64decode(v), dtype="<f4").astype(np.float32)
                               for c, v in entry.get("vectors", {}).items()}
            except _DAMAGED as e:
                log.warning("%s is damaged at line %d (%s); later changes are lost", path, i + 1, e)
                if not self.read_only:
                    _copy(path, f"{path}.corrupt-{time.time_ns()}")
                return False, vectors
            doc["traces"].update((t.id, t) for t in traces)
            for tid in removed:
                doc["traces"].pop(tid, None)
            doc["cues"].update((c.label, c) for c in cues)
            for a, b, w in pairs:
                doc["assoc"].setdefault(a, {})[b] = w
                doc["assoc"].setdefault(b, {})[a] = w
            doc["state"] = state
            vectors.update(new_vectors)
        return not torn, vectors


_DAMAGED = (ValueError, KeyError, TypeError, AttributeError)


def _read_doc(path: str) -> dict:
    """Read and fully parse a store file. Raises one of _DAMAGED if it is malformed."""
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    assoc: dict[str, dict[str, float]] = {}
    for a, row in doc.get("assoc", {}).items():
        for b, w in row.items():
            assoc.setdefault(a, {})[b] = float(w)
            assoc.setdefault(b, {})[a] = float(w)
    return {"cues": {d["label"]: Cue.from_dict(d) for d in doc["cues"]},
            "traces": {d["id"]: Trace.from_dict(d) for d in doc["traces"]},
            "assoc": assoc, "state": dict(doc.get("state") or {}),
            "embedder": doc.get("embedder"), "generation": doc.get("generation")}


def _json_safe(value):
    """Metadata in a form JSON can hold, so one odd value can't block every save."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(v) for v in value]
    return str(value)


def _copy(src: str, dst: str) -> None:
    with open(src, "rb") as f:
        _atomic_write(dst, f.read())


def _flat(meta: dict) -> str:
    return json.dumps(meta, ensure_ascii=False)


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
