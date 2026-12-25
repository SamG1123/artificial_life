//! One open store: the graph, its files, and who may touch them when.
//!
//! Locks are taken in the order compacting, writer, state. Writers append to the
//! log and then change the graph, so the graph never holds what the log doesn't.
//! Recalls only read the state and never wait for the disk to sync.

use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Duration, Instant};

use crate::graph::{Graph, Place, Source, NONE};
use crate::op::{Body, CueVec, Op, Store, Text};
use crate::recall::{Hit, Params, Query, Status};
use crate::storage::{self, log_key, path, read_ops, snap_key, Error, Files, Log, Result};

const MIN_COMPACT: u64 = 8 << 20;
const RETRY: Duration = Duration::from_secs(30);
/// Changing the graph stops all recalls for a moment, so recalls that only
/// strengthen memories save that up.
const TOUCHES: usize = 64;

pub struct State {
    pub graph: Graph,
    pub files: Files,
}

struct Writing {
    log: Option<Log>,
    snapshot_size: u64,
    closed: bool,
}

#[derive(Default)]
struct Syncing {
    file: Option<Arc<File>>,
    done: u64,
}

#[derive(Default)]
struct Wanted {
    sync_by: Option<Instant>,
    compact: Option<Instant>,
    stop: bool,
}

#[derive(Default)]
struct Signal {
    wanted: Mutex<Wanted>,
    wake: Condvar,
}

#[derive(Clone, Debug)]
pub struct Options {
    pub read_only: bool,
    /// Changes reach the disk within this time; 0 means before the call returns.
    pub sync_seconds: f64,
    pub params: Params,
}

pub struct Engine {
    dir: Option<PathBuf>,
    pub options: Options,
    state: RwLock<State>,
    writer: Mutex<Writing>,
    /// Strengthening from recalls that couldn't get the writer lock at once.
    touches: Mutex<Vec<Op>>,
    sync: Mutex<Syncing>,
    written: AtomicU64,
    compacting: Mutex<()>,
    released: AtomicBool,
    failed: Mutex<Option<String>>,
    signal: Arc<Signal>,
    lock: Mutex<Option<File>>,
    warnings: Mutex<Vec<String>>,
}

#[derive(Clone, Debug)]
pub struct HitView {
    pub id: u64,
    pub probability: f64,
    pub score: f64,
    pub text: Text,
    pub kind: String,
    pub created: f64,
    pub importance: f64,
    pub matched: Vec<(String, f64)>,
    pub cues: Vec<String>,
    pub via: &'static str,
}

#[derive(Clone, Debug, Default)]
pub struct RecalledView {
    pub query: Vec<(String, f64)>,
    pub activated: Vec<(String, f64)>,
    pub hits: Vec<HitView>,
    pub null: f64,
    pub completed: Vec<(String, u8, f64, Status)>,
}

pub struct TraceView {
    pub id: u64,
    pub text: Text,
    pub cues: Vec<(String, f64)>,
    pub created: f64,
    pub stated: f64,
    pub kind: String,
    pub importance: f64,
    pub valence: f64,
    pub accesses: Vec<f64>,
    pub links: Vec<(u64, f64)>,
    pub prev: Option<u64>,
    pub next: Option<u64>,
    pub merged: u32,
}

#[derive(Clone, Debug)]
pub struct StoreRules {
    pub dedupe_window: f64,
    pub dedupe_threshold: f64,
    pub session_gap: f64,
    pub max_traces: usize,
}

#[derive(Clone, Debug)]
pub struct Consolidation {
    pub now: f64,
    pub raw_ttl: f64,
    pub merge_threshold: f64,
    pub forget_threshold: f64,
    pub min_forget_age: f64,
    pub assoc_half_life: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Consolidated {
    pub before: usize,
    pub associations_pruned: u64,
    pub text_dropped: usize,
    pub merged: usize,
    pub forgotten: usize,
    pub cues_pruned: usize,
    pub after: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub traces: usize,
    pub cues: usize,
    pub associations: u64,
    pub with_text: usize,
    pub disk_bytes: u64,
}

/// A panic elsewhere must not make every later call fail.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Engine {
    pub fn open(dir: Option<PathBuf>, options: Options) -> Result<Arc<Engine>> {
        let mut warnings = Vec::new();
        let mut held = None;
        let mut state = State { graph: Graph::default(), files: Files::default() };
        let mut log = None;
        let mut snapshot_size = 0;
        let mut damaged = false;
        if let Some(dir) = &dir {
            if options.read_only {
                state = open_for_reading(dir, &mut warnings)?;
            } else {
                fs::create_dir_all(dir)?;
                held = Some(take_lock(dir)?);
                (state, log, snapshot_size, damaged) = open_for_writing(dir, &mut warnings)?;
            }
        }
        let engine = Arc::new(Engine {
            sync: Mutex::new(Syncing { file: log.as_ref().map(|l: &Log| l.file.clone()), done: 0 }),
            writer: Mutex::new(Writing { log, snapshot_size, closed: false }),
            dir,
            options,
            state: RwLock::new(state),
            touches: Mutex::default(),
            written: AtomicU64::new(0),
            compacting: Mutex::new(()),
            released: AtomicBool::new(false),
            failed: Mutex::default(),
            signal: Arc::default(),
            lock: Mutex::new(held),
            warnings: Mutex::new(warnings),
        });
        if engine.persistent() {
            if damaged || engine.read().graph.purge {
                engine.compact()?;
            }
            engine.start_maintenance()?;
        }
        Ok(engine)
    }

    fn persistent(&self) -> bool {
        self.dir.is_some() && !self.options.read_only
    }
    pub fn read(&self) -> RwLockReadGuard<'_, State> {
        self.state.read().unwrap_or_else(PoisonError::into_inner)
    }
    fn change(&self) -> RwLockWriteGuard<'_, State> {
        self.state.write().unwrap_or_else(PoisonError::into_inner)
    }
    pub fn take_warnings(&self) -> Vec<String> {
        std::mem::take(&mut *lock(&self.warnings))
    }
    fn warn(&self, text: String) {
        let mut all = lock(&self.warnings);
        if all.len() < 100 && !all.contains(&text) {
            all.push(text);
        }
    }

    // ── writing ──────────────────────────────────────────────────

    fn writer(&self) -> Result<MutexGuard<'_, Writing>> {
        if self.options.read_only {
            return Err(Error::ReadOnly);
        }
        let mut w = lock(&self.writer);
        if w.closed {
            return Err(Error::Closed);
        }
        let touches = std::mem::take(&mut *lock(&self.touches));
        if !touches.is_empty() {
            self.commit(&mut w, touches)?;
        }
        Ok(w)
    }

    /// Logs operations as one unit, then applies them.
    fn commit(&self, w: &mut Writing, ops: Vec<Op>) -> Result<()> {
        if let Some(why) = &*lock(&self.failed) {
            return Err(io::Error::other(format!("an earlier write failed ({why}); reopen the store")).into());
        }
        let Some(log) = &mut w.log else {
            let mut state = self.change();
            let nowhere = Source { file: 0, payload: 0 };
            ops.into_iter().for_each(|op| state.graph.apply(op, nowhere));
            return Ok(());
        };
        let (payload, at) = log.append(&ops)?;
        drop(ops);
        self.written.fetch_add(1, Ordering::Release);
        // Apply what was written, exactly as a restart would.
        let ops = read_ops(&payload).map_err(|_| io::Error::other("a log record can't be read back"))?;
        let source = Source { file: log_key(log.number), payload: at };
        let mut state = self.change();
        ops.into_iter().for_each(|op| state.graph.apply(op, source));
        let purge = state.graph.purge;
        drop(state);
        if purge || log.len > w.snapshot_size.max(MIN_COMPACT) {
            let mut wanted = lock(&self.signal.wanted);
            if wanted.compact.is_none() {
                wanted.compact = Some(Instant::now());
                self.signal.wake.notify_all();
            }
        }
        Ok(())
    }

    /// Makes changes durable: now, or by the background thread soon.
    fn settle(&self, at_once: bool) -> Result<()> {
        if !self.persistent() {
            return Ok(());
        }
        if at_once || self.options.sync_seconds <= 0.0 {
            return self.sync_now();
        }
        self.sync_later(self.options.sync_seconds);
        Ok(())
    }

    fn sync_later(&self, seconds: f64) {
        if !self.persistent() {
            return;
        }
        let mut wanted = lock(&self.signal.wanted);
        if wanted.sync_by.is_none() {
            wanted.sync_by = Some(Instant::now() + Duration::from_secs_f64(seconds.clamp(0.0, 86400.0)));
            self.signal.wake.notify_all();
        }
    }

    /// Waits until everything written so far is on the disk. Callers that wait
    /// at the same time share one sync.
    fn sync_now(&self) -> Result<()> {
        let target = self.written.load(Ordering::Acquire);
        let mut s = lock(&self.sync);
        if let Some(why) = &*lock(&self.failed) {
            return Err(io::Error::other(why.clone()).into());
        }
        if s.done >= target {
            return Ok(());
        }
        let upto = self.written.load(Ordering::Acquire);
        if let Some(file) = &s.file {
            if let Err(e) = file.sync_data() {
                // What is on the disk is unknown from here on, so stop writing.
                *lock(&self.failed) = Some(e.to_string());
                return Err(e.into());
            }
        }
        s.done = upto;
        Ok(())
    }

    fn run(&self, ops: Vec<Op>, at_once: bool) -> Result<()> {
        let mut w = self.writer()?;
        self.commit(&mut w, ops)?;
        drop(w);
        self.settle(at_once)
    }

    /// Stores a memory, or strengthens the recent one that says the same.
    pub fn store(&self, mut new: Store, rules: &StoreRules) -> Result<(u64, bool)> {
        let mut w = self.writer()?;
        let mut ops = Vec::with_capacity(2);
        let id;
        {
            let state = self.read();
            let g = &state.graph;
            let cues: Vec<(u32, f32)> = new.cues.iter().enumerate().map(|(i, c)| {
                (g.labels.get(&*c.0).copied().unwrap_or(NONE - 1 - i as u32), c.2)
            }).collect();
            let recent = g.recent.iter().rev().filter_map(|r| g.slots.get(r)).map(|s| (*s, g.trace(*s)));
            let same = recent.take_while(|(_, t)| new.created - t.created <= rules.dedupe_window).find(|(_, t)| {
                Graph::same_statement((new.sig, &new.order), (t.sig, &t.order))
                    && Graph::overlap(&cues, &t.cues) >= rules.dedupe_threshold
            });
            if let Some((_, t)) = same {
                id = t.id;
                ops.push(Op::Touch { id, now: new.created, importance: new.importance, stated: true });
            } else {
                id = new.id;
                if let Some((&s, last)) = g.last.and_then(|l| Some((g.slots.get(&l)?, l))) {
                    // A merge can leave the last memory in the middle of a chain.
                    if g.next[s as usize] == NONE && new.created - g.trace(s).created <= rules.session_gap {
                        new.prev = Some(last);
                    }
                }
                let over = (g.len() + 1).saturating_sub(rules.max_traces);
                let now = new.created;
                ops.push(Op::Store(Box::new(new)));
                if over > 0 {
                    // A few extra, so this isn't needed on every store.
                    let count = over + rules.max_traces / 200;
                    ops.push(Op::Remove { ids: g.weakest(count, now, self.options.params.decay_d) });
                }
            }
        }
        let added = matches!(ops[0], Op::Store(_));
        self.commit(&mut w, ops)?;
        drop(w);
        self.settle(false)?;
        Ok((id, added))
    }

    /// Links two memories; false if one of them doesn't exist.
    pub fn link(&self, a: u64, b: u64, weight: f64) -> Result<bool> {
        let mut w = self.writer()?;
        {
            let state = self.read();
            if a == b || !state.graph.slots.contains_key(&a) || !state.graph.slots.contains_key(&b) {
                return Ok(false);
            }
        }
        self.commit(&mut w, vec![Op::Link { a, b, weight }])?;
        drop(w);
        self.settle(false)?;
        Ok(true)
    }

    pub fn associate(&self, a: (String, Option<CueVec>), b: (String, Option<CueVec>), weight: f64, now: f64)
        -> Result<()>
    {
        let (x, y) = (a.0.clone(), b.0.clone());
        let cue = |(label, vec)| Op::Cue { label, kind: 0, now, vec };
        self.run(vec![cue(a), cue(b), Op::Associate { a: x, b: y, weight }], false)
    }

    pub fn set_text(&self, id: u64, text: Text, facets: Vec<u64>, keep_vector: bool) -> Result<()> {
        self.run(vec![Op::SetText { id, facets, keep_vector, body: Body::New(text) }], false)
    }

    /// Forgets on purpose: durable when this returns, and out of every older
    /// file as soon as the background thread has rewritten them.
    pub fn forget(&self, ids: Vec<u64>, labels: Vec<String>, cleared: Vec<(u64, Text, Vec<u64>)>) -> Result<usize> {
        let mut w = self.writer()?;
        let ids: Vec<u64> = {
            let state = self.read();
            ids.into_iter().filter(|i| state.graph.slots.contains_key(i)).collect()
        };
        let count = ids.len();
        if count == 0 && labels.is_empty() && cleared.is_empty() {
            return Ok(0);
        }
        let mut ops: Vec<Op> = cleared.into_iter()
            .map(|(id, text, facets)| Op::SetText { id, facets, keep_vector: false, body: Body::New(text) }).collect();
        ops.extend([Op::Remove { ids }, Op::RemoveCues { labels }, Op::Purge]);
        self.commit(&mut w, ops)?;
        drop(w);
        self.settle(true)?;
        Ok(count)
    }

    pub fn weaker_than(&self, threshold: f64, now: f64) -> Vec<u64> {
        let state = self.read();
        let decay = self.options.params.decay_d;
        state.graph.live().filter(|(s, _)| state.graph.strength(*s, now, decay) < threshold).map(|x| x.1.id).collect()
    }

    /// Declares which embedder is in use. If it is another one than before, all
    /// vectors are dropped, because two models' vectors can't be compared.
    pub fn set_embedder(&self, name: &str) -> Result<()> {
        if self.read().graph.embedder == name {
            return Ok(());
        }
        let op = Op::Embedder { name: name.into() };
        if self.options.read_only {
            self.change().graph.apply(op, Source { file: 0, payload: 0 });
            return Ok(());
        }
        self.run(vec![op], false)
    }

    pub fn set_vectors(&self, cues: Vec<(String, CueVec)>, texts: Vec<(u64, Vec<f32>)>) -> Result<()> {
        let mut ops: Vec<Op> = cues.into_iter().map(|(label, v)| Op::CueVector { label, vec: Some(v) }).collect();
        ops.extend(texts.into_iter().map(|(id, vector)| Op::TextVector { id, vector }));
        if self.options.read_only {
            let mut state = self.change();
            ops.into_iter().for_each(|op| state.graph.apply(op, Source { file: 0, payload: 0 }));
            return Ok(());
        }
        self.run(ops, false)
    }

    // ── reading ──────────────────────────────────────────────────

    fn text_of(&self, state: &State, slot: u32) -> Text {
        let t = state.graph.trace(slot);
        state.files.text(&t.place, t.size).unwrap_or_else(|e| {
            self.warn(format!("the text of memory m_{:016x} can't be read: {e}", t.id));
            Text::default()
        })
    }

    fn view(&self, state: &State, h: &Hit) -> HitView {
        let g = &state.graph;
        let t = g.trace(h.slot);
        let name = |c: u32| g.cue(c).label.to_string();
        HitView {
            id: t.id,
            probability: h.probability,
            score: h.score,
            text: self.text_of(state, h.slot),
            kind: g.kinds[t.kind as usize].to_string(),
            created: t.created,
            importance: g.importance[h.slot as usize],
            matched: h.matched.iter().take(8).map(|&(c, a)| (name(c), a)).collect(),
            cues: g.top_cues(h.slot, 8).into_iter().map(name).collect(),
            via: h.via,
        }
    }

    /// Recall. Memories recalled with at least `reinforce` get stronger.
    pub fn recall(&self, q: &Query, reinforce: Option<f64>) -> RecalledView {
        let mut touches = Vec::new();
        let out = {
            let state = self.read();
            let g = &state.graph;
            let r = g.recall(q, &self.options.params);
            if let Some(least) = reinforce.filter(|_| !self.options.read_only) {
                for h in r.hits.iter().filter(|h| h.probability >= least && matches!(h.via, "cue" | "meaning")) {
                    let id = g.trace(h.slot).id;
                    touches.push(Op::Touch { id, now: q.now, importance: 0.0, stated: false });
                }
            }
            let name = |c: u32| g.cue(c).label.to_string();
            RecalledView {
                activated: r.activated.iter().map(|&(c, a)| (name(c), a)).collect(),
                hits: r.hits.iter().map(|h| self.view(&state, h)).collect(),
                null: r.null,
                completed: r.completed.iter().map(|&(c, p, s)| (name(c), g.cue(c).kind, p, s)).collect(),
                query: r.query,
            }
        };
        if !touches.is_empty() {
            let full = {
                let mut waiting = lock(&self.touches);
                waiting.extend(touches);
                waiting.len() >= TOUCHES
            };
            if full {
                self.strengthen(false);
            }
            self.sync_later(self.options.sync_seconds.max(1.0));
        }
        out
    }

    /// Records the recalls so far. Unless told to `wait`, a busy writer does it.
    fn strengthen(&self, wait: bool) {
        if lock(&self.touches).is_empty() {
            return;
        }
        let mut w = match self.writer.try_lock() {
            Ok(w) => w,
            Err(_) if wait => lock(&self.writer),
            Err(_) => return,
        };
        let touches = std::mem::take(&mut *lock(&self.touches));
        if !w.closed && !touches.is_empty() {
            if let Err(e) = self.commit(&mut w, touches) {
                self.warn(format!("could not record a recall: {e:?}"));
            }
        }
    }

    pub fn predict(&self, q: &Query) -> (Vec<HitView>, Vec<(String, f64)>, Vec<HitView>) {
        let state = self.read();
        let (hits, cues, now) = state.graph.predict(q, &self.options.params);
        (hits.iter().map(|h| self.view(&state, h)).collect(),
         cues.into_iter().map(|(c, a)| (state.graph.cue(c).label.to_string(), a)).collect(),
         now.hits.iter().take(3).map(|h| self.view(&state, h)).collect())
    }

    pub fn get(&self, id: u64) -> Option<TraceView> {
        self.strengthen(true);
        let state = self.read();
        let g = &state.graph;
        let slot = *g.slots.get(&id)?;
        let (t, i) = (g.trace(slot), slot as usize);
        let id_of = |s: u32| (s != NONE).then(|| g.trace(s).id);
        Some(TraceView {
            id,
            text: self.text_of(&state, slot),
            cues: t.cues.iter().map(|&(c, s)| (g.cue(c).label.to_string(), s as f64)).collect(),
            created: t.created,
            stated: g.stated[i],
            kind: g.kinds[t.kind as usize].to_string(),
            importance: g.importance[i],
            valence: t.valence as f64,
            accesses: t.accesses.clone(),
            links: t.links.iter().map(|&(s, w)| (g.trace(s).id, w)).collect(),
            prev: id_of(g.prev[i]),
            next: id_of(g.next[i]),
            merged: t.merged,
        })
    }

    /// Ids in the order the memories were stored.
    pub fn ids(&self) -> Vec<u64> {
        let state = self.read();
        let mut all: Vec<(u64, u64)> = state.graph.live().map(|(_, t)| (t.seq, t.id)).collect();
        all.sort_unstable();
        all.into_iter().map(|x| x.1).collect()
    }

    /// Texts that may contain `needle` (lowercase), a page at a time. Returns
    /// the slot to go on from, or None at the end. Texts that aren't plain ASCII
    /// are always included, since their case and form can differ in more ways.
    pub fn texts_with(&self, needle: &str, from: usize, page: usize) -> (Option<usize>, Vec<(u64, Text)>) {
        let state = self.read();
        let end = (from + page).min(state.graph.traces.len());
        let mut out = Vec::new();
        for slot in from..end {
            let Some(t) = &state.graph.traces[slot] else { continue };
            let text = self.text_of(&state, slot as u32);
            if [&text.gist, &text.meta, &text.raw].into_iter().any(|x| may_contain(x, needle)) {
                out.push((t.id, text));
            }
        }
        ((end < state.graph.traces.len()).then_some(end), out)
    }

    pub fn labels_with(&self, needle: &str) -> Vec<String> {
        let state = self.read();
        state.graph.live_cues().filter(|(_, c)| may_contain(&c.label, needle)).map(|(_, c)| c.label.to_string()).collect()
    }

    pub fn holders(&self, labels: &[String]) -> Vec<u64> {
        let state = self.read();
        let g = &state.graph;
        let mut ids: Vec<u64> = labels.iter().filter_map(|l| g.labels.get(&**l))
            .flat_map(|c| g.cue(*c).posts.iter().map(|s| g.trace(*s).id)).collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    pub fn strength(&self, id: u64, now: f64) -> Option<f64> {
        self.strengthen(true);
        let state = self.read();
        let slot = *state.graph.slots.get(&id)?;
        Some(state.graph.strength(slot, now, self.options.params.decay_d))
    }

    pub fn stats(&self) -> Stats {
        let mut disk_bytes = 0;
        for entry in self.dir.iter().filter_map(|d| fs::read_dir(d).ok()).flatten().flatten() {
            disk_bytes += entry.metadata().map_or(0, |m| m.len());
        }
        let state = self.read();
        let g = &state.graph;
        Stats {
            traces: g.len(),
            cues: g.labels.len(),
            associations: g.edge_count / 2,
            with_text: g.live().filter(|(_, t)| t.size.raw > 0).count(),
            disk_bytes,
        }
    }

    // ── consolidation ────────────────────────────────────────────

    /// Sleep-time maintenance, in steps, so that recalls go on in between.
    pub fn consolidate(&self, c: &Consolidation) -> Result<Consolidated> {
        let mut out = Consolidated::default();
        let step = |op: Op| -> Result<()> {
            let mut w = self.writer()?;
            self.commit(&mut w, vec![op])
        };
        let (last, edges) = {
            let g = &self.read().graph;
            out.before = g.len();
            out.text_dropped = g.live().filter(|(_, t)| t.size.raw > 0 && t.created < c.now - c.raw_ttl).count();
            (g.last_consolidation, g.edge_count)
        };
        let elapsed = last.map_or(0.0, |l| (c.now - l).max(0.0));
        if elapsed > 0.0 && c.assoc_half_life > 0.0 {
            let factor = 0.5f64.powf(elapsed / c.assoc_half_life);
            let parts = (edges / 2_000_000 + 1) as u32;
            for part in 0..parts {
                step(Op::Decay { factor, prune_below: 0.02, part, parts })?;
            }
            out.associations_pruned = edges.saturating_sub(self.read().graph.edge_count) / 2;
        }
        if out.text_dropped > 0 {
            step(Op::DropRaw { before: c.now - c.raw_ttl })?;
        }

        // Each round can leave merged memories that match others in turn.
        for _ in 0..20 {
            let pairs: Vec<(u64, u64)> = {
                let g = &self.read().graph;
                g.near_duplicates(c.merge_threshold).into_iter().map(|(a, b)| (g.trace(a).id, g.trace(b).id)).collect()
            };
            if pairs.is_empty() {
                break;
            }
            for (a, b) in pairs {
                out.merged += self.merge(a, b, c.now)? as usize;
            }
        }

        let weak: Vec<u64> = {
            let g = &self.read().graph;
            g.live().filter(|(s, t)| {
                c.now - t.created > c.min_forget_age && g.importance[*s as usize] < 0.8
                    && g.strength(*s, c.now, self.options.params.decay_d) < c.forget_threshold
            }).map(|x| x.1.id).collect()
        };
        out.forgotten = weak.len();
        for ids in weak.chunks(5000) {
            step(Op::Remove { ids: ids.to_vec() })?;
        }
        out.cues_pruned = self.read().graph.orphans().len();
        if out.cues_pruned > 0 {
            step(Op::PruneOrphans)?;
        }
        step(Op::Consolidated { now: c.now })?;
        out.after = self.read().graph.len();
        self.settle(true)?;
        Ok(out)
    }

    fn merge(&self, a: u64, b: u64, now: f64) -> Result<bool> {
        let mut w = self.writer()?;
        let ops = {
            let state = self.read();
            let g = &state.graph;
            let (Some(&x), Some(&y)) = (g.slots.get(&a), g.slots.get(&b)) else { return Ok(false) };
            let decay = self.options.params.decay_d;
            let (k, d) = if g.strength(y, now, decay) > g.strength(x, now, decay) { (y, x) } else { (x, y) };
            let (keep, drop) = (g.trace(k), g.trace(d));
            let (mut text, other) = (self.text_of(&state, k), self.text_of(&state, d));
            let before = text.clone();
            if other.gist.chars().count() > text.gist.chars().count() {
                text.gist = other.gist;
            }
            if text.raw.is_empty() {
                text.raw = other.raw;
            }
            let mut ops = Vec::with_capacity(2);
            if text != before {
                ops.push(Op::SetText {
                    id: keep.id, facets: keep.facets.to_vec(), keep_vector: true, body: Body::New(text),
                });
            }
            ops.push(Op::Merge { keep: keep.id, drop: drop.id, now });
            ops
        };
        self.commit(&mut w, ops)?;
        Ok(true)
    }

    // ── files ────────────────────────────────────────────────────

    /// Writes a new snapshot, then deletes everything older.
    ///
    /// Writers wait only while the graph part is written; recalls don't wait.
    /// A crash at any point leaves either the old snapshot with all logs since,
    /// or the new one.
    pub fn compact(&self) -> Result<()> {
        let _one = lock(&self.compacting);
        let Some(dir) = self.dir.as_deref().filter(|_| !self.released.load(Ordering::Acquire)) else {
            return Ok(());
        };
        let part = dir.join("pcmdb.snap.tmp");
        let result = self.write_snapshot(dir, &part);
        if result.is_err() {
            let _ = fs::remove_file(&part);
        }
        result
    }

    fn write_snapshot(&self, dir: &Path, part: &Path) -> Result<()> {
        let file = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(part)?;
        let (number, begin, copies, files) = {
            let mut w = lock(&self.writer);
            let Some(old) = w.log.as_ref().map(|l| l.number) else { return Ok(()) };
            self.sync_now()?;
            let number = old + 1;
            let (begin, copies) = {
                let state = self.read();
                storage::write_graph(&file, &state.graph)?
            };
            let log = Log::create(dir, number)?;
            let mut state = self.change();
            state.files.add(log_key(number), log.file.clone(), None);
            state.graph.purge = false;
            lock(&self.sync).file = Some(log.file.clone());
            w.log = Some(log);
            (number, begin, copies, state.files.clone())
        };
        let finish = || -> Result<(u64, File)> {
            storage::write_texts(&file, begin, &copies, &files)?;
            let size = file.metadata()?.len();
            fs::rename(part, path(dir, number, "snap"))?;
            storage::sync_dir(dir)?;
            Ok((size, File::open(path(dir, number, "snap"))?))
        };
        let (size, main) = finish().inspect_err(|_| self.change().graph.purge = true)?;
        let main = Arc::new(main);
        let bak = path(dir, number, "snap.bak");
        let second = storage::copy(dir, &path(dir, number, "snap"), &bak).and_then(|_| File::open(&bak));
        if let Err(e) = &second {
            self.warn(format!("could not write {}: {e}", bak.display()));
        }

        {
            let mut state = self.change();
            let State { graph, files } = &mut *state;
            for c in &copies {
                if let Some(t) = &mut graph.traces[c.slot as usize] {
                    if t.id == c.id && t.place == c.from {
                        t.place = Place::Disk { file: snap_key(number), at: begin + c.to };
                    }
                }
            }
            files.drop_before(snap_key(number));
            files.add(snap_key(number), main, second.ok().map(Arc::new));
        }
        drop(files);
        lock(&self.writer).snapshot_size = size;
        self.remove_before(dir, number);
        Ok(())
    }

    fn remove_before(&self, dir: &Path, number: u32) {
        for e in delete_before(dir, number) {
            self.warn(e);
        }
    }

    fn start_maintenance(self: &Arc<Self>) -> io::Result<()> {
        let (weak, signal) = (Arc::downgrade(self), self.signal.clone());
        std::thread::Builder::new().name("pcmdb".into()).spawn(move || loop {
            let (sync, compact);
            {
                let mut wanted = lock(&signal.wanted);
                loop {
                    if wanted.stop {
                        return;
                    }
                    let now = Instant::now();
                    let due = |t: Option<Instant>| t.is_some_and(|t| t <= now);
                    if due(wanted.sync_by) || due(wanted.compact) {
                        sync = due(wanted.sync_by);
                        compact = due(wanted.compact);
                        break;
                    }
                    let next = [wanted.sync_by, wanted.compact].into_iter().flatten().min();
                    let wait = next.map_or(Duration::from_secs(3600), |t| t - now);
                    wanted = signal.wake.wait_timeout(wanted, wait).unwrap_or_else(PoisonError::into_inner).0;
                }
                if sync {
                    wanted.sync_by = None;
                }
            }
            let Some(engine) = weak.upgrade() else { return };
            if sync {
                engine.strengthen(true);
                if let Err(e) = engine.sync_now() {
                    engine.warn(format!("could not save: {e:?}"));
                }
            }
            if compact {
                let result = engine.compact();
                // Only now, so that commits meanwhile don't ask for another one.
                let mut wanted = lock(&signal.wanted);
                wanted.compact = None;
                if let Err(e) = result {
                    engine.warn(format!("could not write a snapshot, will retry: {e:?}"));
                    wanted.compact = Some(Instant::now() + RETRY);
                } else if engine.read().graph.purge {
                    wanted.compact = Some(Instant::now());
                }
            }
        })?;
        Ok(())
    }

    /// Everything on disk, and nothing forgotten left in older files.
    pub fn flush(&self) -> Result<()> {
        if !self.persistent() || self.released.load(Ordering::Acquire) {
            return Ok(());
        }
        drop(self.writer()?);
        self.finish()
    }

    fn finish(&self) -> Result<()> {
        self.sync_now()?;
        drop(lock(&self.compacting)); // one that is running may be all it takes
        while self.read().graph.purge {
            self.compact()?;
        }
        Ok(())
    }

    /// Saves and lets another process open the store. Reading still works.
    pub fn close(&self) -> Result<()> {
        if !self.persistent() {
            lock(&self.writer).closed = true;
            return Ok(());
        }
        let last = self.writer();
        match last {
            Ok(mut w) => w.closed = true,
            Err(Error::Closed) => return Ok(()),
            Err(_) => lock(&self.writer).closed = true,
        }
        let result = self.finish();
        lock(&self.signal.wanted).stop = true;
        self.signal.wake.notify_all();
        let _none_running = lock(&self.compacting);
        self.released.store(true, Ordering::Release);
        *lock(&self.lock) = None;
        result
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.close();
        lock(&self.signal.wanted).stop = true;
        self.signal.wake.notify_all();
    }
}

fn may_contain(text: &str, needle: &str) -> bool {
    if !text.is_ascii() {
        return true;
    }
    let (t, n) = (text.as_bytes(), needle.as_bytes());
    n.is_empty() || t.windows(n.len()).any(|w| w.eq_ignore_ascii_case(n))
}

fn delete_before(dir: &Path, number: u32) -> Vec<String> {
    let mut failed = Vec::new();
    for suffix in ["snap", "snap.bak", "log"] {
        for n in storage::list(dir, suffix).unwrap_or_default().into_iter().filter(|n| *n < number) {
            let file = path(dir, n, suffix);
            // A virus scanner or indexer can hold a file for a moment.
            let mut result = fs::remove_file(&file);
            for wait in [10, 50, 200] {
                if result.is_ok() {
                    break;
                }
                std::thread::sleep(Duration::from_millis(wait));
                result = fs::remove_file(&file);
            }
            if let Err(e) = result {
                failed.push(format!("could not delete {}: {e}", file.display()));
            }
        }
    }
    failed
}

fn take_lock(dir: &Path) -> Result<File> {
    let file = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(dir.join("pcmdb.lock"))?;
    match file.try_lock() {
        Ok(()) => Ok(file),
        Err(fs::TryLockError::WouldBlock) => Err(Error::Locked),
        Err(fs::TryLockError::Error(e)) => Err(e.into()),
    }
}

fn newest_snapshot(dir: &Path) -> io::Result<Option<u32>> {
    Ok(storage::list(dir, "snap")?.into_iter().chain(storage::list(dir, "snap.bak")?).max())
}

fn open_for_writing(dir: &Path, warnings: &mut Vec<String>) -> Result<(State, Option<Log>, u64, bool)> {
    for left_over in ["pcmdb.snap.tmp", "pcmdb.copy.tmp"] {
        let _ = fs::remove_file(dir.join(left_over));
    }
    let snapshot = newest_snapshot(dir)?;
    let (graph, files) = match snapshot {
        Some(n) => storage::load_snapshot(dir, n, false, warnings)?,
        None => Default::default(),
    };
    let mut state = State { graph, files };
    let first = snapshot.unwrap_or(0);
    let size = snapshot.map_or(0, |n| fs::metadata(path(dir, n, "snap")).map_or(0, |m| m.len()));
    let mut damaged = false;
    let mut last = None;
    for n in storage::list(dir, "log")?.into_iter().filter(|n| *n >= first) {
        let name = path(dir, n, "log");
        let mut file = OpenOptions::new().read(true).write(true).open(&name)?;
        let found = storage::replay(&mut file, n, &mut state.graph)?;
        if found.damaged {
            damaged = true;
            let aside = storage::set_aside(dir, &name, true)?;
            warnings.push(format!("{} was damaged; what could be read was kept, and the file as it was is {}",
                                  name.display(), aside.display()));
        }
        let file = Arc::new(file);
        state.files.add(log_key(n), file.clone(), None);
        last = Some(Log { number: n, file, len: found.end });
    }
    let log = match last {
        Some(log) if log.file.metadata()?.len() < log.len => {
            // Not even the header made it to the disk.
            fs::remove_file(path(dir, log.number, "log"))?;
            Log::create(dir, log.number + 1)?
        }
        Some(log) => {
            if !damaged {
                log.file.set_len(log.len)?; // cut off a half-written record
            }
            log
        }
        None => Log::create(dir, first.max(1))?,
    };
    state.files.add(log_key(log.number), log.file.clone(), None);
    if let Some(n) = snapshot {
        warnings.extend(delete_before(dir, n));
    }
    Ok((state, Some(log), size, damaged))
}

/// The writer may replace files meanwhile, so try again if some are gone.
fn open_for_reading(dir: &Path, warnings: &mut Vec<String>) -> Result<State> {
    let mut tries = 0;
    loop {
        match read_store(dir, warnings) {
            Err(Error::Io(e)) if e.kind() == io::ErrorKind::NotFound && tries < 20 && dir.exists() => {
                tries += 1;
                std::thread::sleep(Duration::from_millis(5 << tries.min(5)));
            }
            Err(Error::Io(e)) if e.kind() == io::ErrorKind::NotFound && !dir.exists() => {
                return Ok(State { graph: Graph::default(), files: Files::default() });
            }
            other => return other,
        }
    }
}

fn read_store(dir: &Path, warnings: &mut Vec<String>) -> Result<State> {
    let snapshot = newest_snapshot(dir)?;
    // Open the logs first: they stay readable even if they get deleted.
    let mut logs = Vec::new();
    for n in storage::list(dir, "log")?.into_iter().filter(|n| *n >= snapshot.unwrap_or(0)) {
        logs.push((n, File::open(path(dir, n, "log"))?));
    }
    if snapshot.is_some_and(|s| logs.first().is_some_and(|l| l.0 != s)) {
        return Err(io::Error::from(io::ErrorKind::NotFound).into());
    }
    if newest_snapshot(dir)? != snapshot {
        return Err(io::Error::from(io::ErrorKind::NotFound).into());
    }
    let (graph, files) = match snapshot {
        Some(n) => storage::load_snapshot(dir, n, true, warnings)?,
        None => Default::default(),
    };
    let mut state = State { graph, files };
    for (n, mut file) in logs {
        if storage::replay(&mut file, n, &mut state.graph)?.damaged {
            warnings.push(format!("{} is damaged; what could be read is used", path(dir, n, "log").display()));
        }
        state.files.add(log_key(n), Arc::new(file), None);
    }
    Ok(state)
}
