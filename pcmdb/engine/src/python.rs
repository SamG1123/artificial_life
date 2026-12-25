//! The Python module `pcmdb_engine`. Work happens without the GIL.

use std::path::PathBuf;
use std::sync::Arc;

use pyo3::create_exception;
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::engine::{Consolidation, Engine, HitView, Options, StoreRules};
use crate::graph::label_hash;
use crate::op::{Body, CueVec, Store, Text};
use crate::recall::{Filter, Params, Query, Status};
use crate::storage::Error;

create_exception!(pcmdb_engine, PCMDBLocked, PyRuntimeError, "The store is already open for writing.");
create_exception!(pcmdb_engine, PCMDBReadOnly, PyRuntimeError, "A write was tried on a read-only or closed store.");

impl From<Error> for PyErr {
    fn from(e: Error) -> PyErr {
        match e {
            Error::Io(e) => PyOSError::new_err(e.to_string()),
            Error::Locked => PCMDBLocked::new_err("the store is already open for writing (is the agent running?)"),
            Error::ReadOnly => PCMDBReadOnly::new_err("this PCMDB is read-only"),
            Error::Closed => PCMDBReadOnly::new_err("this PCMDB is closed"),
            Error::Damaged(what) => PyOSError::new_err(format!("damaged store: {what}")),
            Error::Version(v) => PyOSError::new_err(format!("the store has format version {v}, which this PCMDB can't read")),
            Error::TooBig => PyValueError::new_err("too much data for one change"),
        }
    }
}

fn name(id: u64) -> String {
    format!("m_{id:016x}")
}

fn parse(id: &str) -> Option<u64> {
    let hex = id.strip_prefix("m_").filter(|h| h.len() == 16 && !h.starts_with('+'))?;
    u64::from_str_radix(hex, 16).ok()
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

fn cue_vector(bytes: Option<&[u8]>) -> Option<CueVec> {
    bytes.map(|b| CueVec::new(&floats(b)))
}

fn raw(text: &Text) -> Option<&str> {
    (!text.raw.is_empty()).then_some(&*text.raw)
}

type Pairs = Vec<(String, f64)>;

#[pyclass(name = "Engine", frozen)]
struct PyEngine(Arc<Engine>);

fn hit<'py>(py: Python<'py>, h: &HitView) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("id", name(h.id))?;
    d.set_item("probability", h.probability)?;
    d.set_item("score", h.score)?;
    d.set_item("gist", &h.text.gist)?;
    d.set_item("raw", raw(&h.text))?;
    d.set_item("kind", &h.kind)?;
    d.set_item("created", h.created)?;
    d.set_item("importance", h.importance)?;
    d.set_item("matched", h.matched.clone())?;
    d.set_item("cues", h.cues.clone())?;
    d.set_item("via", h.via)?;
    Ok(d)
}

fn hits<'py>(py: Python<'py>, all: &[HitView]) -> PyResult<Vec<Bound<'py, PyDict>>> {
    all.iter().map(|h| hit(py, h)).collect()
}

fn params(p: &Bound<'_, PyAny>) -> PyResult<Params> {
    macro_rules! read {
        ($($field:ident),*) => { Params { $($field: p.getattr(stringify!($field))?.extract()?),* } };
    }
    Ok(read!(hops, hop_decay, max_active, fuzzy_threshold, fuzzy_top, length_norm, saturation, share_forward,
             share_back, spread_weight, vector_weight, importance_weight, recency_weight, decay_d, match_cues_model,
             match_text_model, pool, temperature, hebbian_lr, max_pair_cues, context_weight))
}

#[pymethods]
impl PyEngine {
    #[new]
    fn new(py: Python<'_>, path: Option<PathBuf>, read_only: bool, sync_seconds: f64, params: &Bound<'_, PyAny>)
        -> PyResult<Self>
    {
        let options = Options { read_only, sync_seconds, params: self::params(params)? };
        Ok(PyEngine(py.detach(|| Engine::open(path, options))?))
    }

    fn take_warnings(&self) -> Vec<String> {
        self.0.take_warnings()
    }

    /// Which of these labels aren't cues yet.
    fn unknown(&self, labels: Vec<String>) -> Vec<String> {
        let state = self.0.read();
        labels.into_iter().filter(|l| !state.graph.labels.contains_key(&**l)).collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn store(&self, py: Python<'_>, id: u64, cues: Vec<(String, u8, f32, Option<Vec<u8>>)>, now: f64, importance: f64,
             valence: f32, kind: String, sig: u64, order: Vec<String>, facets: Vec<u64>, vector: Option<&[u8]>,
             gist: String, meta: String, raw: String, rules: (f64, f64, f64, usize)) -> PyResult<(String, bool)>
    {
        let p = &self.0.options.params;
        let new = Store {
            id, created: now, importance, valence, kind, sig, facets, prev: None,
            order: order.iter().map(|l| label_hash(l)).collect(),
            cues: cues.into_iter().map(|(l, k, s, v)| (l, k, s, cue_vector(v.as_deref()))).collect(),
            learning_rate: p.hebbian_lr,
            max_pairs: p.max_pair_cues as u32,
            vector: vector.map_or(Vec::new(), floats),
            body: Body::New(Text { gist, meta, raw }),
        };
        let rules = StoreRules {
            dedupe_window: rules.0, dedupe_threshold: rules.1, session_gap: rules.2, max_traces: rules.3,
        };
        let (id, added) = py.detach(|| self.0.store(new, &rules))?;
        Ok((name(id), added))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn recall<'py>(&self, py: Python<'py>, cues: Pairs, context: Pairs, vectors: Vec<(String, Vec<u8>)>,
                   text_vector: Option<&[u8]>, now: f64, limit: usize, expand: bool, spread: bool,
                   filter: Option<(Option<f64>, Option<f64>, Vec<(Vec<u64>, Option<u64>)>)>, complete: Option<f64>,
                   reinforce: Option<f64>)
        -> PyResult<(Pairs, Pairs, Vec<Bound<'py, PyDict>>, f64, Vec<(String, u8, f64, &'static str)>)>
    {
        let q = query(cues, context, vectors, text_vector, now, limit, expand, spread,
                      filter.map(|(since, until, all)| Filter { since, until, all }), complete);
        let r = py.detach(|| self.0.recall(&q, reinforce));
        let status = |s| match s {
            Status::Cue => "cue",
            Status::Supported => "supported",
            Status::Inferred => "inferred",
        };
        let completed = r.completed.into_iter().map(|(l, k, p, s)| (l, k, p, status(s))).collect();
        Ok((r.query, r.activated, hits(py, &r.hits)?, r.null, completed))
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn predict<'py>(&self, py: Python<'py>, cues: Pairs, context: Pairs, vectors: Vec<(String, Vec<u8>)>,
                    text_vector: Option<&[u8]>, now: f64, limit: usize)
        -> PyResult<(Vec<Bound<'py, PyDict>>, Pairs, Vec<Bound<'py, PyDict>>)>
    {
        let q = query(cues, context, vectors, text_vector, now, limit, false, true, None, None);
        let (next, cues, matched) = py.detach(|| self.0.predict(&q));
        Ok((hits(py, &next)?, cues, hits(py, &matched)?))
    }

    fn get<'py>(&self, py: Python<'py>, id: &str) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(t) = parse(id).and_then(|id| self.0.get(id)) else { return Ok(None) };
        let d = PyDict::new(py);
        d.set_item("id", name(t.id))?;
        let cues = PyDict::new(py);
        for (label, salience) in &t.cues {
            cues.set_item(label, salience)?;
        }
        d.set_item("cues", cues)?;
        d.set_item("created", t.created)?;
        d.set_item("gist", &t.text.gist)?;
        d.set_item("raw", raw(&t.text))?;
        d.set_item("kind", t.kind)?;
        d.set_item("importance", t.importance)?;
        d.set_item("valence", t.valence)?;
        d.set_item("accesses", t.accesses)?;
        let links = PyDict::new(py);
        for (id, weight) in t.links {
            links.set_item(name(id), weight)?;
        }
        d.set_item("links", links)?;
        d.set_item("prev", t.prev.map(name))?;
        d.set_item("next", t.next.map(name))?;
        d.set_item("merged", t.merged)?;
        d.set_item("meta", &t.text.meta)?;
        d.set_item("stated", t.stated)?;
        Ok(Some(d))
    }

    fn ids(&self, py: Python<'_>) -> Vec<String> {
        py.detach(|| self.0.ids().into_iter().map(name).collect())
    }

    /// The embedding of a memory's text, if it has one.
    fn text_vector(&self, id: &str) -> Option<Vec<f32>> {
        let state = self.0.read();
        let slot = *state.graph.slots.get(&parse(id)?)?;
        state.graph.trace(slot).has_vector.then(|| state.graph.vector(slot).to_vec())
    }

    /// (label, kind, holders, created, last seen) of every cue.
    fn cues(&self, py: Python<'_>) -> Vec<(String, u8, usize, f64, f64)> {
        py.detach(|| self.0.read().graph.live_cues()
            .map(|(_, c)| (c.label.to_string(), c.kind, c.posts.len(), c.created, c.last_seen)).collect())
    }

    /// (a, b, weight) of every association, each once.
    fn associations(&self, py: Python<'_>) -> Vec<(String, String, f32)> {
        py.detach(|| {
            let state = self.0.read();
            let g = &state.graph;
            g.live_cues().flat_map(|(_, c)| c.edges.iter().map(move |(o, w)| (c, g.cue(*o), *w)))
                .filter(|(a, b, _)| a.label < b.label)
                .map(|(a, b, w)| (a.label.to_string(), b.label.to_string(), w)).collect()
        })
    }

    /// Panics if the graph contradicts itself (tests).
    fn check(&self) {
        self.0.read().graph.check();
    }

    fn link(&self, py: Python<'_>, a: &str, b: &str, weight: f64) -> PyResult<bool> {
        let (Some(a), Some(b)) = (parse(a), parse(b)) else { return Ok(false) };
        Ok(py.detach(|| self.0.link(a, b, weight))?)
    }

    fn associate(&self, py: Python<'_>, a: (String, Option<Vec<u8>>), b: (String, Option<Vec<u8>>), weight: f64,
                 now: f64) -> PyResult<()>
    {
        let cue = |(label, v): (String, Option<Vec<u8>>)| (label, cue_vector(v.as_deref()));
        let (a, b) = (cue(a), cue(b));
        Ok(py.detach(|| self.0.associate(a, b, weight, now))?)
    }

    fn set_text(&self, py: Python<'_>, id: &str, gist: String, meta: String, raw: String, facets: Vec<u64>)
        -> PyResult<()>
    {
        let Some(id) = parse(id) else { return Ok(()) };
        Ok(py.detach(|| self.0.set_text(id, Text { gist, meta, raw }, facets, true))?)
    }

    /// Forgets memories and cues; `cleared` replaces the text of memories that stay.
    #[allow(clippy::type_complexity)]
    fn forget(&self, py: Python<'_>, ids: Vec<String>, labels: Vec<String>,
              cleared: Vec<(String, String, String, String, Vec<u64>)>) -> PyResult<usize>
    {
        let ids = ids.iter().filter_map(|i| parse(i)).collect();
        let cleared = cleared.into_iter().filter_map(|(id, gist, meta, raw, facets)| {
            Some((parse(&id)?, Text { gist, meta, raw }, facets))
        }).collect();
        Ok(py.detach(|| self.0.forget(ids, labels, cleared))?)
    }

    fn weaker_than(&self, py: Python<'_>, threshold: f64, now: f64) -> Vec<String> {
        py.detach(|| self.0.weaker_than(threshold, now).into_iter().map(name).collect())
    }

    fn strength(&self, id: &str, now: f64) -> Option<f64> {
        self.0.strength(parse(id)?, now)
    }

    #[allow(clippy::type_complexity)]
    fn texts_with(&self, py: Python<'_>, needle: &str, start: usize, page: usize)
        -> (Option<usize>, Vec<(String, String, String, String)>)
    {
        let (next, found) = py.detach(|| self.0.texts_with(needle, start, page));
        (next, found.into_iter().map(|(id, t)| (name(id), t.gist, t.meta, t.raw)).collect())
    }

    fn labels_with(&self, py: Python<'_>, needle: &str) -> Vec<String> {
        py.detach(|| self.0.labels_with(needle))
    }

    fn holders(&self, py: Python<'_>, labels: Vec<String>) -> Vec<String> {
        py.detach(|| self.0.holders(&labels).into_iter().map(name).collect())
    }

    fn consolidate(&self, py: Python<'_>, now: f64, raw_ttl: f64, merge_threshold: f64, forget_threshold: f64,
                   min_forget_age: f64, assoc_half_life: f64) -> PyResult<Vec<(&'static str, u64)>>
    {
        let c = Consolidation { now, raw_ttl, merge_threshold, forget_threshold, min_forget_age, assoc_half_life };
        let r = py.detach(|| self.0.consolidate(&c))?;
        Ok(vec![
            ("traces_before", r.before as u64), ("associations_pruned", r.associations_pruned),
            ("text_dropped", r.text_dropped as u64), ("merged", r.merged as u64),
            ("forgotten", r.forgotten as u64), ("cues_pruned", r.cues_pruned as u64),
            ("traces_after", r.after as u64),
        ])
    }

    fn stats(&self, py: Python<'_>) -> (usize, usize, u64, usize, u64) {
        let s = py.detach(|| self.0.stats());
        (s.traces, s.cues, s.associations, s.with_text, s.disk_bytes)
    }

    fn set_embedder(&self, py: Python<'_>, name: &str) -> PyResult<()> {
        Ok(py.detach(|| self.0.set_embedder(name))?)
    }

    /// Cues, and memories, that have no vector yet (at most `limit` of each).
    fn without_vectors(&self, py: Python<'_>, limit: usize) -> (Vec<String>, Vec<String>) {
        py.detach(|| {
            let state = self.0.read();
            let g = &state.graph;
            (g.live_cues().filter(|(_, c)| c.vec.is_none()).take(limit).map(|(_, c)| c.label.to_string()).collect(),
             g.live().filter(|(_, t)| !t.has_vector).take(limit).map(|(_, t)| name(t.id)).collect())
        })
    }

    fn set_vectors(&self, py: Python<'_>, cues: Vec<(String, Vec<u8>)>, texts: Vec<(String, Vec<u8>)>) -> PyResult<()> {
        let cues = cues.into_iter().map(|(l, v)| (l, CueVec::new(&floats(&v)))).collect();
        let texts = texts.into_iter().filter_map(|(i, v)| Some((parse(&i)?, floats(&v)))).collect();
        Ok(py.detach(|| self.0.set_vectors(cues, texts))?)
    }

    fn compact(&self, py: Python<'_>) -> PyResult<()> {
        Ok(py.detach(|| self.0.compact())?)
    }

    fn flush(&self, py: Python<'_>) -> PyResult<()> {
        Ok(py.detach(|| self.0.flush())?)
    }

    fn close(&self, py: Python<'_>) -> PyResult<()> {
        Ok(py.detach(|| self.0.close())?)
    }
}

#[allow(clippy::too_many_arguments)]
fn query(cues: Pairs, context: Pairs, vectors: Vec<(String, Vec<u8>)>, text_vector: Option<&[u8]>, now: f64,
         limit: usize, expand: bool, spread: bool, filter: Option<Filter>, complete: Option<f64>) -> Query {
    Query {
        cues, context, now, limit, expand, spread, filter, complete,
        vectors: vectors.into_iter().map(|(l, v)| (l, floats(&v))).collect(),
        text_vector: text_vector.map_or(Vec::new(), floats),
    }
}

#[pymodule]
fn pcmdb_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEngine>()?;
    m.add("PCMDBLocked", m.py().get_type::<PCMDBLocked>())?;
    m.add("PCMDBReadOnly", m.py().get_type::<PCMDBReadOnly>())?;
    Ok(())
}
