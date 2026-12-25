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

The memory graph and the files are handled by PCMDB's own engine (engine/, in
Rust); this layer turns text into cues and results into dicts. Thread-safe.
Every change is in the log when the call returns, and forced to disk within
autosave_seconds (0 = before the call returns), FORGET at once.
One process at a time can write to a directory (PCMDBLocked otherwise);
others can open it with read_only=True. close() releases it.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import math
import os
import secrets
import threading
import time
import weakref
from typing import Callable, Iterable

import numpy as np

try:
    from pcmdb_engine import Engine
except ImportError as e:
    raise ImportError("PCMDB's engine isn't installed. Build it with Rust (https://rustup.rs): "
                      "pip install ./pcmdb/engine") from e

from .embed import HashEmbedder, default_threshold
from .extract import (NEGATION, STOPWORDS, CueExtractor, clean_text, make_gist, mentions,
                      normalize_label, statement_shape, time_cues, valence_of)
from .pcgm import PCGMParams
from .reconstruct import humanize_age, reconstruct
from .types import CUE_KINDS, Hit, RecallResult

log = logging.getLogger("pcmdb")

DAY = 86400.0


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
        autosave_seconds: float = 1.0,
        max_traces: int = 1_000_000,
        session_gap: float = 1800.0,       # traces closer than this are linked in time
        dedupe_window: float = 600.0,
        dedupe_threshold: float = 0.9,
        merge_threshold: float = 0.85,
        forget_threshold: float = -2.8,    # about 15 months for an ordinary, unused memory
        min_forget_age: float = DAY,
        assoc_half_life: float = 14 * DAY,
        reinforce_threshold: float = 0.5,
        read_only: bool = False,
    ):
        self.path = path
        self.embedder = embedder or HashEmbedder()
        params = params or PCGMParams(fuzzy_threshold=default_threshold(self.embedder))
        self.params = params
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

        self.read_only = read_only
        self._edit = threading.RLock()          # for changes that read a text first

        if path and os.path.exists(os.path.join(path, "pcmdb.json")):
            log.warning("%s holds a store in the old JSON format, which is not read", path)
        self._engine = Engine(path or None, bool(path) and read_only, float(autosave_seconds), params)
        try:
            self._embed_what_is_missing()
        except BaseException:
            self._engine.close()
            raise
        self._log_warnings()
        if path and not read_only:
            ref = weakref.ref(self)
            self._at_exit = lambda: (db := ref()) and db.close()
            atexit.register(self._at_exit)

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

    def _text_vector(self, text: str | None) -> bytes | None:
        """Embedding of a whole text. Only for embedders that capture meaning,
        and never in pure PCGM mode, since a vector gives away much of the text."""
        if not text or self.raw_ttl <= 0 or default_threshold(self.embedder) >= 0.70:
            return None
        return self._encode(text)

    def _encode(self, text: str) -> bytes:
        return np.asarray(self.embedder.encode(text), dtype="<f4").tobytes()

    def _new_vectors(self, labels: Iterable[str]) -> dict[str, bytes]:
        """Vectors of the labels that aren't cues yet."""
        return {c: self._encode(c) for c in self._engine.unknown(list(labels))}

    def _query(self, text: str, context: dict | None) -> tuple:
        """The first arguments of the engine's recall and predict."""
        q, ctx = self._query_cues(text, context)
        vectors = self._new_vectors(c for c in {**q, **ctx} if len(c) >= self.params.min_fuzzy_len)
        return list(q.items()), list(ctx.items()), list(vectors.items()), self._text_vector(clean_text(text))

    def _embed_what_is_missing(self) -> None:
        """Embed cues and texts again if the store was made with another embedder."""
        e = self._engine
        e.set_embedder(self._embedder_name())
        while cues := e.without_vectors(2000)[0]:
            e.set_vectors([(c, self._encode(c)) for c in cues], [])
        if default_threshold(self.embedder) < 0.70 and self.raw_ttl > 0:
            batch = []
            for tid in e.without_vectors(1 << 40)[1]:
                t = e.get(tid)
                if t and (vec := self._text_vector(t["raw"] or t["gist"])):
                    batch.append((tid, vec))
                if len(batch) == 500:
                    e.set_vectors([], batch)
                    batch = []
            if batch:
                e.set_vectors([], batch)

    def _log_warnings(self) -> None:
        for text in self._engine.take_warnings():
            log.warning("%s", text)

    # ── STORE ─────────────────────────────────────────────────────

    def store(self, text: str, *, importance: float = 0.5, kind: str = "event",
              cues: Iterable[str] | dict | None = None, context: dict | None = None,
              meta: dict | None = None, gist: str | None = None,
              keep_raw: bool | None = None, now: float | None = None,
              add_time_cues: bool = True) -> str | None:
        """Store an experience. Returns its trace id (or the id of the recent
        near-duplicate it reinforced), or None if no cues could be found."""
        now = time.time() if now is None else now
        text, kind = clean_text(text), clean_text(kind)
        extracted = self._cues_from(text, cues, context, now, add_time_cues)
        if not any(k not in ("time", "negation") for k, _ in extracted.values()):
            return None
        trace_cues = {label: sal for label, (_, sal) in extracted.items()}
        importance = 0.5 if math.isnan(importance) else max(0.0, min(1.0, importance))
        order, sig = statement_shape(text, trace_cues, [normalize_label(c) for c in cues or ()])
        keep = (self.raw_ttl > 0) if keep_raw is None else keep_raw
        meta = _json_safe(meta or {})
        vectors = self._new_vectors(trace_cues)
        tid, _ = self._engine.store(
            secrets.randbits(64),
            [(label, _kind_index(k), sal, vectors.get(label)) for label, (k, sal) in extracted.items()],
            float(now), importance, valence_of(extracted), kind, int(sig, 16), order, _facets(kind, meta),
            self._text_vector(text), (clean_text(gist) or make_gist(text)) if self.keep_gist else "",
            _flat(meta), text if keep else "",
            (self.dedupe_window, self.dedupe_threshold, self.session_gap, self.max_traces))
        return tid

    # ── RECALL ────────────────────────────────────────────────────

    def recall(self, query: str, *, limit: int = 5, context: dict | None = None,
               reconstruct_memory: bool = False, reinforce: bool = True,
               now: float | None = None, as_dict: bool = True, where: dict | None = None,
               since: float | None = None, until: float | None = None):
        """Memories cued by *query*, with probabilities.

        *where* keeps memories whose kind or metadata has these values (a list
        means any of them); *since* / *until* limit when they were created."""
        result, completed = self._recall(query, limit, context, now, _filter(where, since, until), reinforce,
                                         True, 0.15 if reconstruct_memory else None)
        if not as_dict:
            return result
        out = result.to_dict()
        if reconstruct_memory:
            out["reconstruction"] = reconstruct(
                result, [(c, CUE_KINDS[k], p, status) for c, k, p, status in completed])
        return out

    def _recall(self, query, limit, context, now, wanted, reinforce, spread, complete):
        now = time.time() if now is None else now
        query_cues, activated, hits, null, completed = self._engine.recall(
            *self._query(query, context), float(now), max(0, int(limit)), True, spread, wanted, complete,
            self.reinforce_threshold if reinforce else None)
        return RecallResult(dict(query_cues), activated, [Hit(**h) for h in hits], null), completed

    def context_text(self, query: str, *, limit: int = 4, context: dict | None = None,
                     min_probability: float = 0.05, now: float | None = None,
                     where: dict | None = None, max_null: float = 0.7) -> str:
        """Short text block of memories cued by *query*, for any consumer (a prompt, a UI)."""
        now = time.time() if now is None else now
        try:
            # The associated cues aren't shown, so they needn't be worked out.
            result, _ = self._recall(query, limit, context, now, _filter(where, None, None), True, False, None)
        except Exception as e:
            log.warning("recall failed: %s", e)
            return ""
        if result.null_probability > max_null:
            return ""                    # probably nothing relevant: say nothing
        lines = []
        for h in result.hits:
            if h.probability < (min_probability if h.via != "link" else max(min_probability, 0.15)):
                continue
            body = (h.raw or h.gist or "cues: " + ", ".join(h.cues[:6])).replace("\n", " ")
            lines.append(f"- (p={h.probability:.2f}, {humanize_age(h.created, now)}, {h.kind}"
                         f"{', via ' + h.via if h.via != 'cue' else ''}) {body[:220]}")
        return "\n".join(lines)

    # ── ASSOCIATE ─────────────────────────────────────────────────

    def associate(self, a: str, b: str, weight: float = 0.7, relation: str | None = None) -> bool:
        """Link two memories (trace ids) or two concepts (cue labels)."""
        with self._edit:
            if self._engine.link(a, b, float(weight)):
                if relation:
                    t = self._engine.get(a)
                    meta = json.loads(t["meta"] or "{}")
                    meta.setdefault("relations", {})[b] = clean_text(relation)
                    self._engine.set_text(a, t["gist"], _flat(meta), t["raw"] or "", _facets(t["kind"], meta))
                return True
        la, lb = normalize_label(a), normalize_label(b)
        if not la or not lb or la == lb:
            return False
        vectors = self._new_vectors([la, lb])
        self._engine.associate((la, vectors.get(la)), (lb, vectors.get(lb)), float(weight), time.time())
        return True

    # ── PREDICT ───────────────────────────────────────────────────

    def predict(self, text: str, *, limit: int = 5, context: dict | None = None,
                now: float | None = None) -> dict:
        now = time.time() if now is None else now
        memories, cues, matched = self._engine.predict(*self._query(text, context), float(now), max(0, int(limit)))
        return {"memories": [Hit(**h).to_dict() for h in memories],
                "cues": [[c, round(a, 3)] for c, a in cues],
                "matched_now": [Hit(**h).to_dict() for h in matched]}

    # ── CONSOLIDATE ───────────────────────────────────────────────

    def consolidate(self, now: float | None = None) -> dict:
        """Sleep-time maintenance. Safe to call often; work scales with time passed."""
        now = time.time() if now is None else now
        with self._edit:
            stats = dict(self._engine.consolidate(
                float(now), float(self.raw_ttl), self.merge_threshold, self.forget_threshold,
                self.min_forget_age, self.assoc_half_life))
        self._log_warnings()
        return stats

    # ── FORGET ────────────────────────────────────────────────────

    def forget(self, trace_id: str) -> bool:
        return self._engine.forget([trace_id], [], []) > 0

    def forget_cue(self, label: str, drop_traces: bool = True) -> int:
        """Forget a concept. With drop_traces, every memory mentioning it goes too;
        without, those memories stay but lose the cue and any text that names it.

        The stored text is searched as well, because long texts have words that
        didn't make it into the cue set. Returns how many memories were affected."""
        phrase, label = label, normalize_label(label)
        if not label or label == NEGATION:
            return 0
        e = self._engine
        # "will" or "it" would match nearly every text: exact cue only.
        search = not all(w in STOPWORDS for w in phrase.lower().split())
        start = phrase.lower().strip()[:3]          # endings may differ, beginnings don't

        def named(text: str | None) -> bool:
            return bool(search and text and mentions(text, phrase))

        with self._edit:
            labels = [c for c in e.labels_with(start) if c != label and named(c)] if search else []
            labels += [] if e.unknown([label]) else [label]
            ids = set(e.holders(labels))
            page = 0 if search else None
            while page is not None:
                page, texts = e.texts_with(start, page, 20000)
                ids.update(tid for tid, gist, meta, raw in texts if named(raw) or named(gist) or named(meta))
            cleared = []
            if not drop_traces:
                for t in filter(None, map(e.get, ids)):
                    meta = {k: v for k, v in json.loads(t["meta"] or "{}").items() if not named(_flat({k: v}))}
                    cleared.append((t["id"], "" if named(t["gist"]) else t["gist"], _flat(meta),
                                    "" if named(t["raw"]) else t["raw"] or "", _facets(t["kind"], meta)))
            e.forget(list(ids) if drop_traces else [], labels, cleared)
        return len(ids)

    def forget_weak(self, threshold: float | None = None, now: float | None = None) -> int:
        now = time.time() if now is None else now
        threshold = self.forget_threshold if threshold is None else threshold
        return self._engine.forget(self._engine.weaker_than(threshold, now), [], [])

    # ── inspection ────────────────────────────────────────────────

    def get(self, trace_id: str) -> dict | None:
        t = self._engine.get(trace_id)
        if t is not None:
            t["meta"] = json.loads(t["meta"] or "{}")
        return t

    def ids(self) -> list[str]:
        """Ids of all memories, oldest entry first."""
        return self._engine.ids()

    def strength(self, trace_id: str, now: float | None = None) -> float | None:
        return self._engine.strength(trace_id, time.time() if now is None else now)

    def stats(self) -> dict:
        traces, cues, associations, with_text, size = self._engine.stats()
        return {"traces": traces, "cues": cues, "associations": associations,
                "traces_with_text": with_text, "cue_only_traces": traces - with_text,
                "embedder": self._embedder_name(), "path": self.path, "disk_bytes": size}

    def mql(self, query: str) -> dict:
        from .mql import execute
        return execute(self, query)

    # ── persistence ───────────────────────────────────────────────

    def flush(self) -> None:
        """Wait until everything is on disk and forgotten data is out of all files."""
        self._engine.flush()
        self._log_warnings()

    def close(self) -> None:
        """Save and let another process open the store. Later writes raise PCMDBReadOnly."""
        if hasattr(self, "_at_exit"):
            atexit.unregister(self._at_exit)
        try:
            self._engine.close()
        finally:
            self._log_warnings()

    def __enter__(self) -> "PCMDB":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _embedder_name(self) -> str:
        return getattr(self.embedder, "backend", type(self.embedder).__name__)


def _kind_index(kind: str) -> int:
    return CUE_KINDS.index(kind if kind in CUE_KINDS else "keyword")


def _json_safe(value):
    """Metadata in a form JSON can hold, so one odd value can't block every save."""
    if value is None or isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, dict):
        return {clean_text(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(v) for v in value]
    return clean_text(value)


def _flat(meta: dict) -> str:
    return json.dumps(meta, ensure_ascii=False) if meta else ""


def _facet(*parts) -> int:
    """A number that stands for a metadata key, or a key with its value."""
    def plain(v):
        if isinstance(v, (int, float)):         # 1, 1.0 and True are equal in Python too
            return repr(float(v)) if abs(v) < 2 ** 53 else repr(v)
        return [plain(x) for x in v] if isinstance(v, list) else v
    text = json.dumps([[type(p).__name__ == "str", plain(p)] for p in parts], sort_keys=True)
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little")


def _facets(kind: str, meta: dict) -> list[int]:
    out = [_facet("kind", kind)]
    for k, v in meta.items():
        if k != "kind":
            out += [_facet(k), _facet(k, v)]
    return out


def _filter(where: dict | None, since: float | None, until: float | None):
    if not where and since is None and until is None:
        return None
    need = []
    for k, v in (where or {}).items():
        wanted = _json_safe(list(v) if isinstance(v, (list, tuple, set)) else [v])
        # Asking for None also finds memories without that key.
        need.append(([_facet(k, x) for x in wanted], _facet(k) if None in wanted else None))
    return since, until, need
