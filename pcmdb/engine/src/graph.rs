//! The cue graph in memory, and how operations change it.
//!
//! Memories (traces) and cues live in slots that are reused. A memory's text is
//! usually on disk; the graph keeps only its place.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use crate::op::{Body, CueVec, Op, Store, Text, TextSize};
use crate::util::{crc32, Map};

pub const NONE: u32 = u32::MAX;
pub const NEGATION: u8 = 7; // index in CUE_KINDS (types.py)
const MAX_ACCESSES: usize = 20;
const RECENT: usize = 20;

#[derive(Clone, Debug, PartialEq)]
pub enum Place {
    Memory(Arc<Text>),
    Disk { file: u32, at: u64 },
}

#[derive(Debug)]
pub struct Trace {
    pub id: u64,
    pub seq: u64,
    pub created: f64,
    pub valence: f32,
    pub kind: u32,
    pub merged: u32,
    pub sig: u64,
    pub has_vector: bool,
    pub cues: Box<[(u32, f32)]>,
    pub order: Box<[u32]>,
    pub facets: Box<[u64]>,
    pub accesses: Vec<f64>,
    pub links: Vec<(u32, f64)>,
    pub place: Place,
    pub size: TextSize,
}

#[derive(Debug)]
pub struct Cue {
    pub label: Arc<str>,
    pub kind: u8,
    pub created: f64,
    pub last_seen: f64,
    pub vec: Option<CueVec>,
    /// Slots of the memories that hold this cue, in no particular order.
    pub posts: Vec<u32>,
    pub edges: Map<u32, f32>,
    /// For a cue with many associations, those strong enough to spread.
    pub strong: Option<Box<Strong>>,
}

/// All neighbours whose weight is at least `bar`. Spreading needs a higher
/// weight the more associations a cue has, so most of a hub's never count.
#[derive(Debug)]
pub struct Strong {
    pub bar: f32,
    size: usize,
    pub cues: Map<u32, f32>,
}

/// Activation gained from one association has to exceed this.
pub const LEAST_GAIN: f64 = 0.01;
const HUB: usize = 128;

impl Cue {
    fn set_edge(&mut self, other: u32, w: f32) -> bool {
        let old = self.edges.insert(other, w);
        if let Some(s) = &mut self.strong {
            if w >= s.bar {
                s.cues.insert(other, w);
            } else {
                s.cues.remove(&other);
            }
        }
        if self.edges.len() >= self.strong.as_ref().map_or(HUB, |s| s.size * 2) {
            self.find_strong();
        }
        old.is_none()
    }
    fn remove_edge(&mut self, other: u32) -> bool {
        let old = self.edges.remove(&other);
        if let Some(s) = &mut self.strong {
            s.cues.remove(&other);
        }
        old.is_some()
    }
    fn find_strong(&mut self) {
        let size = self.edges.len();
        self.strong = (size >= HUB).then(|| {
            // The least weight that counts at full activation and the default decay.
            let bar = (LEAST_GAIN / 0.5 * (1.0 + (size as f64).ln_1p()) * 0.999) as f32;
            Box::new(Strong { bar, size, cues: self.edges.iter().filter(|e| *e.1 >= bar).map(|e| (*e.0, *e.1)).collect() })
        });
    }
}

#[derive(Default)]
pub struct Graph {
    pub traces: Vec<Option<Box<Trace>>>,
    // Per trace slot, kept apart from the traces because recall scans them.
    pub lengths: Vec<u16>,
    pub prev: Vec<u32>,
    pub next: Vec<u32>,
    pub stated: Vec<f64>,
    pub importance: Vec<f64>,
    pub vectors: Vec<f32>,
    pub dim: usize,

    pub cues: Vec<Option<Box<Cue>>>,
    pub labels: HashMap<Arc<str>, u32>,
    /// Per vector dimension, the cues with a value there (sparse vectors only).
    pub grams: Vec<Vec<(u32, f32)>>,

    pub slots: Map<u64, u32>,
    pub kinds: Vec<Arc<str>>,
    pub recent: VecDeque<u64>,
    pub cue_entries: u64,
    pub edge_count: u64,
    pub next_seq: u64,
    /// Memories from this one on haven't been compared for merging yet.
    pub unmerged_from: u64,
    pub last: Option<u64>,
    pub last_consolidation: Option<f64>,
    pub embedder: String,
    pub purge: bool,
    free_traces: Vec<u32>,
    free_cues: Vec<u32>,
}

/// Where the text of a replayed operation lies: the file and its payload's offset.
#[derive(Clone, Copy)]
pub struct Source {
    pub file: u32,
    pub payload: u64,
}

pub fn label_hash(label: &str) -> u32 {
    crc32(label.as_bytes())
}

fn place(body: Body, source: Source) -> (Place, TextSize) {
    match body {
        Body::New(text) => {
            let size = text.size();
            (Place::Memory(Arc::new(text)), size)
        }
        Body::At(at, size) => {
            (Place::Disk { file: source.file, at: source.payload + at as u64 }, size)
        }
    }
}

impl Graph {
    pub fn len(&self) -> usize {
        self.slots.len()
    }
    pub fn trace(&self, slot: u32) -> &Trace {
        self.traces[slot as usize].as_ref().expect("live trace")
    }
    fn trace_mut(&mut self, slot: u32) -> &mut Trace {
        self.traces[slot as usize].as_mut().expect("live trace")
    }
    pub fn cue(&self, c: u32) -> &Cue {
        self.cues[c as usize].as_ref().expect("live cue")
    }
    fn cue_mut(&mut self, c: u32) -> &mut Cue {
        self.cues[c as usize].as_mut().expect("live cue")
    }
    pub fn live(&self) -> impl Iterator<Item = (u32, &Trace)> {
        self.traces.iter().enumerate().filter_map(|(i, t)| Some((i as u32, &**t.as_ref()?)))
    }
    pub fn live_cues(&self) -> impl Iterator<Item = (u32, &Cue)> {
        self.cues.iter().enumerate().filter_map(|(i, c)| Some((i as u32, &**c.as_ref()?)))
    }
    pub fn vector(&self, slot: u32) -> &[f32] {
        &self.vectors[slot as usize * self.dim..][..self.dim]
    }

    // ── operations ───────────────────────────────────────────────

    pub fn apply(&mut self, op: Op, source: Source) {
        match op {
            Op::Store(s) => self.store(*s, source),
            Op::Touch { id, now, importance, stated } => {
                if let Some(&s) = self.slots.get(&id) {
                    let t = self.trace_mut(s);
                    t.accesses.push(now);
                    keep_latest(&mut t.accesses);
                    let i = s as usize;
                    self.importance[i] = self.importance[i].max(importance);
                    if stated {
                        self.stated[i] = self.stated[i].max(now);
                    }
                }
            }
            Op::Link { a, b, weight } => {
                if let (Some(&a), Some(&b)) = (self.slots.get(&a), self.slots.get(&b)) {
                    self.link(a, b, weight);
                }
            }
            Op::Cue { label, kind, now, vec } => {
                self.add_cue(&label, kind, now, vec);
            }
            Op::Associate { a, b, weight } => {
                if let (Some(&a), Some(&b)) = (self.labels.get(&*a), self.labels.get(&*b)) {
                    let old = self.weight(a, b);
                    self.set_weight(a, b, old.max(weight.clamp(0.0, 0.99) as f32));
                }
            }
            Op::Remove { ids } => {
                let slots: Vec<u32> = ids.iter().filter_map(|i| self.slots.get(i).copied()).collect();
                self.remove_traces(&slots);
            }
            Op::RemoveCues { labels } => {
                let cues = labels.iter().filter_map(|l| self.labels.get(&**l).copied()).collect();
                self.remove_cues(cues);
            }
            Op::SetText { id, facets, keep_vector, body } => {
                if let Some(&s) = self.slots.get(&id) {
                    let (place, size) = place(body, source);
                    let t = self.trace_mut(s);
                    t.place = place;
                    t.size = size;
                    t.facets = facets.into();
                    if !keep_vector {
                        self.set_vector(s, &[]);
                    }
                }
            }
            Op::Merge { keep, drop, now } => self.merge(keep, drop, now),
            Op::DropRaw { before } => {
                for t in self.traces.iter_mut().flatten() {
                    if t.created < before && t.size.raw > 0 {
                        t.size.raw = 0;
                        if let Place::Memory(text) = &mut t.place {
                            Arc::make_mut(text).raw = String::new();
                        }
                    }
                }
            }
            Op::Decay { factor, prune_below, part, parts } => {
                let mut pruned = 0;
                for c in self.cues.iter_mut().flatten() {
                    if parts > 1 && label_hash(&c.label) % parts != part {
                        continue;
                    }
                    let before = c.edges.len();
                    c.edges.retain(|_, w| {
                        *w = (*w as f64 * factor) as f32;
                        *w as f64 >= prune_below
                    });
                    pruned += (before - c.edges.len()) as u64;
                    if c.edges.len() * 4 < c.edges.capacity() {
                        c.edges.shrink_to_fit();
                    }
                    c.find_strong();
                }
                self.edge_count -= pruned;
            }
            Op::PruneOrphans => {
                let orphans = self.orphans();
                self.remove_cues(orphans);
            }
            Op::Consolidated { now } => {
                self.last_consolidation = Some(now);
                self.unmerged_from = self.next_seq;
            }
            Op::Embedder { name } => {
                self.embedder = name;
                self.cues.iter_mut().flatten().for_each(|c| c.vec = None);
                self.traces.iter_mut().flatten().for_each(|t| t.has_vector = false);
                self.grams.clear();
                self.vectors = Vec::new();
                self.dim = 0;
            }
            Op::CueVector { label, vec } => {
                if let Some(&c) = self.labels.get(&*label) {
                    if self.cue(c).vec.is_none() {
                        self.set_cue_vector(c, vec);
                    }
                }
            }
            Op::TextVector { id, vector } => {
                if let Some(&s) = self.slots.get(&id) {
                    self.set_vector(s, &vector);
                }
            }
            Op::Purge => self.purge = true,
        }
    }

    fn store(&mut self, s: Store, source: Source) {
        if self.slots.contains_key(&s.id) {
            return;
        }
        let mut cues: Vec<(u32, f32)> = Vec::with_capacity(s.cues.len());
        for (label, kind, salience, vec) in s.cues {
            let c = self.add_cue(&label, kind, s.created, vec);
            match cues.iter_mut().find(|x| x.0 == c) {
                Some(x) => x.1 = x.1.max(salience),
                None => cues.push((c, salience)),
            }
        }
        let kind = self.kind(&s.kind);
        let (place, size) = place(s.body, source);
        let trace = Trace {
            id: s.id,
            seq: self.next_seq,
            created: s.created,
            valence: s.valence,
            kind,
            merged: 1,
            sig: s.sig,
            has_vector: false,
            cues: cues.into(),
            order: s.order.into(),
            facets: s.facets.into(),
            accesses: vec![s.created],
            links: Vec::new(),
            place,
            size,
        };
        let slot = self.insert(trace, s.importance, s.created);
        self.set_vector(slot, &s.vector);
        if let Some(&p) = s.prev.and_then(|p| self.slots.get(&p)) {
            if p != slot && self.next[p as usize] == NONE {
                self.next[p as usize] = slot;
                self.prev[slot as usize] = p;
            }
        }
        self.last = Some(s.id);
        self.strengthen(slot, s.learning_rate, s.max_pairs as usize);
    }

    /// Puts a trace in a slot and in the posting lists.
    pub fn insert(&mut self, trace: Trace, importance: f64, stated: f64) -> u32 {
        let slot = self.free_traces.pop().unwrap_or_else(|| {
            self.traces.push(None);
            self.lengths.push(0);
            self.prev.push(NONE);
            self.next.push(NONE);
            self.stated.push(0.0);
            self.importance.push(0.0);
            self.vectors.resize(self.traces.len() * self.dim, 0.0);
            self.traces.len() as u32 - 1
        });
        let i = slot as usize;
        for &(c, _) in &trace.cues {
            self.cue_mut(c).posts.push(slot);
        }
        self.cue_entries += trace.cues.len() as u64;
        self.lengths[i] = trace.cues.len().min(u16::MAX as usize) as u16;
        self.importance[i] = importance;
        self.stated[i] = stated;
        self.slots.insert(trace.id, slot);
        self.next_seq = self.next_seq.max(trace.seq + 1);
        self.recent.push_back(trace.id);
        if self.recent.len() > RECENT {
            self.recent.pop_front();
        }
        self.traces[i] = Some(Box::new(trace));
        slot
    }

    pub fn kind(&mut self, name: &str) -> u32 {
        match self.kinds.iter().position(|k| &**k == name) {
            Some(i) => i as u32,
            None => {
                self.kinds.push(name.into());
                self.kinds.len() as u32 - 1
            }
        }
    }

    pub fn set_vector(&mut self, slot: u32, vector: &[f32]) {
        if self.dim == 0 && !vector.is_empty() {
            self.dim = vector.len();
            self.vectors = vec![0.0; self.traces.len() * self.dim];
        }
        let known = !vector.is_empty() && vector.len() == self.dim;
        let at = slot as usize * self.dim;
        if known {
            self.vectors[at..at + self.dim].copy_from_slice(vector);
        } else {
            self.vectors[at..at + self.dim].fill(0.0);
        }
        self.trace_mut(slot).has_vector = known;
    }

    pub fn add_cue(&mut self, label: &str, kind: u8, now: f64, vec: Option<CueVec>) -> u32 {
        if let Some(&c) = self.labels.get(label) {
            let cue = self.cue_mut(c);
            cue.last_seen = cue.last_seen.max(now);
            cue.kind = cue.kind.min(kind); // the more specific kind wins
            if cue.vec.is_none() {
                self.set_cue_vector(c, vec);
            }
            return c;
        }
        let label: Arc<str> = label.into();
        let cue = Cue {
            label: label.clone(),
            kind,
            created: now,
            last_seen: now,
            vec: None,
            posts: Vec::new(),
            edges: Map::default(),
            strong: None,
        };
        let c = self.free_cues.pop().unwrap_or_else(|| {
            self.cues.push(None);
            self.cues.len() as u32 - 1
        });
        self.cues[c as usize] = Some(Box::new(cue));
        self.labels.insert(label, c);
        self.set_cue_vector(c, vec);
        c
    }

    fn set_cue_vector(&mut self, c: u32, vec: Option<CueVec>) {
        if let Some(CueVec::Sparse(values)) = &vec {
            for &(d, x) in values {
                let d = d as usize;
                if d >= self.grams.len() {
                    self.grams.resize(d + 1, Vec::new());
                }
                self.grams[d].push((c, x));
            }
        }
        self.cue_mut(c).vec = vec;
    }

    // ── associations ─────────────────────────────────────────────

    pub fn weight(&self, a: u32, b: u32) -> f32 {
        self.cue(a).edges.get(&b).copied().unwrap_or(0.0)
    }

    pub fn set_weight(&mut self, a: u32, b: u32, w: f32) {
        if a == b {
            return;
        }
        if self.cue_mut(a).set_edge(b, w) {
            self.edge_count += 1;
        }
        if self.cue_mut(b).set_edge(a, w) {
            self.edge_count += 1;
        }
    }

    /// Hebbian learning: cues of one memory become associated.
    fn strengthen(&mut self, slot: u32, rate: f64, max_cues: usize) {
        // "not" goes with everything, so linking it would only add noise.
        let mut top: Vec<(u32, f32)> = self.trace(slot).cues.iter().copied()
            .filter(|(c, _)| self.cue(*c).kind != NEGATION).collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1)); // stable: ties keep the text's order
        top.truncate(max_cues);
        for (i, &(a, sa)) in top.iter().enumerate() {
            for &(b, sb) in &top[i + 1..] {
                let w = self.weight(a, b) as f64;
                self.set_weight(a, b, (w + rate * sa as f64 * sb as f64 * (1.0 - w)) as f32);
            }
        }
    }

    fn link(&mut self, a: u32, b: u32, weight: f64) {
        if a == b {
            return;
        }
        let find = |t: &Trace, o: u32| t.links.iter().position(|(s, _)| *s == o);
        let old = find(self.trace(a), b).map_or(0.0, |i| self.trace(a).links[i].1);
        let w = old.max(weight.clamp(0.0, 1.0));
        for (x, y) in [(a, b), (b, a)] {
            let t = self.trace_mut(x);
            match find(t, y) {
                Some(i) => t.links[i].1 = w,
                None => t.links.push((y, w)),
            }
        }
    }

    // ── removing and merging ─────────────────────────────────────

    pub fn remove_traces(&mut self, slots: &[u32]) {
        let mut gone = Vec::with_capacity(slots.len());
        for &s in slots {
            let i = s as usize;
            if self.traces[i].is_none() {
                continue;
            }
            self.set_vector(s, &[]);
            let t = self.traces[i].take().expect("checked");
            self.slots.remove(&t.id);
            let (p, n) = (self.prev[i], self.next[i]);
            if p != NONE {
                self.next[p as usize] = n;
            }
            if n != NONE {
                self.prev[n as usize] = p;
            }
            (self.prev[i], self.next[i]) = (NONE, NONE);
            self.lengths[i] = 0;
            for (o, _) in &t.links {
                if let Some(other) = &mut self.traces[*o as usize] {
                    other.links.retain(|(x, _)| *x != s);
                }
            }
            self.cue_entries -= t.cues.len() as u64;
            if self.last == Some(t.id) {
                self.last = None;
            }
            self.recent.retain(|r| *r != t.id);
            gone.push((s, t));
        }
        if let [(s, t)] = &gone[..] {
            for &(c, _) in &t.cues {
                let posts = &mut self.cue_mut(c).posts;
                if let Some(at) = posts.iter().position(|x| x == s) {
                    posts.swap_remove(at);
                }
            }
        } else {
            // One pass over each posting list, however many traces go.
            let mut touched: Vec<u32> = gone.iter().flat_map(|(_, t)| t.cues.iter().map(|x| x.0)).collect();
            touched.sort_unstable();
            touched.dedup();
            for c in touched {
                let traces = &self.traces;
                let cue = self.cues[c as usize].as_mut().expect("live cue");
                cue.posts.retain(|s| traces[*s as usize].is_some());
            }
        }
        self.free_traces.extend(gone.iter().map(|(s, _)| *s));
    }

    pub fn orphans(&self) -> Vec<u32> {
        self.live_cues().filter(|(_, c)| c.posts.is_empty() && c.edges.is_empty()).map(|(i, _)| i).collect()
    }

    fn remove_cues(&mut self, cues: Vec<u32>) {
        let mut in_grams = false;
        for &c in &cues {
            let Some(cue) = self.cues[c as usize].take() else { continue };
            self.labels.remove(&cue.label);
            in_grams |= matches!(cue.vec, Some(CueVec::Sparse(_)));
            self.edge_count -= cue.edges.len() as u64;
            for o in cue.edges.keys() {
                if let Some(other) = &mut self.cues[*o as usize] {
                    self.edge_count -= other.remove_edge(c) as u64;
                }
            }
            let hash = label_hash(&cue.label);
            for &s in &cue.posts {
                let t = self.traces[s as usize].as_mut().expect("live trace");
                t.cues = t.cues.iter().copied().filter(|x| x.0 != c).collect();
                t.order = t.order.iter().copied().filter(|x| *x != hash).collect();
                self.lengths[s as usize] = t.cues.len().min(u16::MAX as usize) as u16;
                self.cue_entries -= 1;
            }
        }
        if in_grams {
            for list in &mut self.grams {
                list.retain(|(c, _)| self.cues[*c as usize].is_some());
            }
        }
        self.free_cues.extend(cues);
    }

    /// Everything but the text, which the caller decides on (Op::SetText).
    fn merge(&mut self, keep: u64, drop: u64, now: f64) {
        let (Some(&k), Some(&d)) = (self.slots.get(&keep), self.slots.get(&drop)) else { return };
        if k == d {
            return;
        }
        let (ki, di) = (k as usize, d as usize);
        let was_last = self.last == Some(drop);
        let vector = (!self.trace(k).has_vector && self.trace(d).has_vector).then(|| self.vector(d).to_vec());
        self.stated[ki] = self.stated[ki].max(self.stated[di]);
        self.importance[ki] = self.importance[ki].max(self.importance[di]);
        let other = self.traces[di].as_ref().expect("live trace");
        let (cues, links) = (other.cues.clone(), other.links.clone());
        let (order, merged, created) = (other.order.clone(), other.merged, other.created);
        let mut accesses = other.accesses.clone();
        self.remove_traces(&[d]);

        accesses.push(created);
        let t = self.trace_mut(k);
        accesses.extend(&t.accesses);
        accesses.sort_by(f64::total_cmp);
        keep_latest(&mut accesses);
        t.accesses = accesses;
        t.merged += merged;
        t.created = t.created.min(created);
        if order.len() > t.order.len() {
            t.order = order;
        }
        let mut all = t.cues.to_vec();
        for (c, s) in cues {
            match all.iter_mut().find(|x| x.0 == c) {
                Some(x) => x.1 = x.1.max(s),
                None => {
                    all.push((c, s));
                    let cue = self.cue_mut(c);
                    cue.posts.push(k);
                    cue.last_seen = cue.last_seen.max(now);
                    self.cue_entries += 1;
                }
            }
        }
        self.lengths[ki] = all.len().min(u16::MAX as usize) as u16;
        self.trace_mut(k).cues = all.into();
        for (o, w) in links {
            if o != k {
                self.link(k, o, w);
            }
        }
        if let Some(v) = vector {
            self.set_vector(k, &v);
        }
        if was_last {
            self.last = Some(keep);
        }
    }

    // ── statements ───────────────────────────────────────────────

    /// Weighted Jaccard overlap of two cue sets.
    pub fn overlap(a: &[(u32, f32)], b: &[(u32, f32)]) -> f64 {
        let (mut low, mut high) = (0.0, 0.0);
        for (c, x) in a {
            let y = b.iter().find(|o| o.0 == *c).map_or(0.0, |o| o.1);
            low += x.min(y) as f64;
            high += x.max(y) as f64;
        }
        high += b.iter().filter(|o| !a.iter().any(|x| x.0 == o.0)).map(|o| o.1 as f64).sum::<f64>();
        if high > 0.0 { low / high } else { 0.0 }
    }

    /// True if one says what the other says, give or take extra detail. An added
    /// word is an elaboration; a replaced or moved one is another fact.
    pub fn same_statement(a: (u64, &[u32]), b: (u64, &[u32])) -> bool {
        let (short, long) = if a.1.len() <= b.1.len() { (a.1, b.1) } else { (b.1, a.1) };
        let mut rest = long.iter();
        a.0 == b.0 && short.iter().all(|x| rest.any(|y| y == x))
    }

    /// Pairs worth merging where at least one memory is new since the last time.
    pub fn near_duplicates(&self, threshold: f64) -> Vec<(u32, u32)> {
        let mut pairs = Vec::new();
        for (s, t) in self.live().filter(|(_, t)| t.seq >= self.unmerged_from) {
            // Its most telling cue: a near-duplicate shares it.
            let telling = |x: &(u32, f32)| x.1 as f64 / (1 + self.cue(x.0).posts.len()) as f64;
            let Some(anchor) = t.cues.iter().max_by(|a, b| telling(a).total_cmp(&telling(b))) else { continue };
            for &o in &self.cue(anchor.0).posts {
                let other = self.trace(o);
                if o == s || (other.seq >= self.unmerged_from && other.seq > t.seq && other.sig == t.sig
                    && self.shares_anchor(other, s))
                {
                    continue; // found from the other side
                }
                if Self::same_statement((t.sig, &t.order), (other.sig, &other.order))
                    && Self::overlap(&t.cues, &other.cues) >= threshold
                {
                    pairs.push((s, o));
                }
            }
        }
        pairs
    }

    fn shares_anchor(&self, t: &Trace, with: u32) -> bool {
        let telling = |x: &(u32, f32)| x.1 as f64 / (1 + self.cue(x.0).posts.len()) as f64;
        let anchor = t.cues.iter().max_by(|a, b| telling(a).total_cmp(&telling(b)));
        anchor.is_some_and(|a| self.trace(with).cues.iter().any(|c| c.0 == a.0))
    }

    // ── strength ─────────────────────────────────────────────────

    /// How well a memory is kept: recent, often used and important ones last.
    /// Decides what is forgotten, not what is recalled.
    pub fn strength(&self, slot: u32, now: f64, decay: f64) -> f64 {
        let t = self.trace(slot);
        let level: f64 = t.accesses.iter().map(|a| ((now - a).max(60.0) / 3600.0).powf(-decay)).sum();
        0.6 * level.ln() + 1.5 * (self.importance[slot as usize] - 0.5) + 0.3 * (t.merged.max(1) as f64).ln()
    }

    /// The weakest memories, important ones last.
    pub fn weakest(&self, count: usize, now: f64, decay: f64) -> Vec<u64> {
        let mut all: Vec<(f64, u64)> = self.live().map(|(s, t)| {
            let vip = if self.importance[s as usize] >= 0.8 { 5.0 } else { 0.0 };
            (self.strength(s, now, decay) + vip, t.id)
        }).collect();
        let count = count.min(all.len());
        if count < all.len() {
            all.select_nth_unstable_by(count, |a, b| a.0.total_cmp(&b.0));
        }
        all[..count].iter().map(|x| x.1).collect()
    }

    /// Panics if any derived number or list disagrees with the traces (tests).
    pub fn check(&self) {
        let mut entries = 0;
        for (s, t) in self.live() {
            let i = s as usize;
            assert_eq!(self.slots[&t.id], s);
            assert_eq!(self.lengths[i] as usize, t.cues.len());
            entries += t.cues.len() as u64;
            for (c, _) in &t.cues {
                assert_eq!(self.cue(*c).posts.iter().filter(|x| **x == s).count(), 1);
            }
            for (o, w) in &t.links {
                assert!(self.trace(*o).links.contains(&(s, *w)));
            }
            assert!(self.prev[i] == NONE || self.next[self.prev[i] as usize] == s);
            assert!(self.next[i] == NONE || self.prev[self.next[i] as usize] == s);
        }
        assert_eq!(entries, self.cue_entries);
        assert_eq!(self.live().count(), self.slots.len());
        assert_eq!(self.live_cues().count(), self.labels.len());
        let mut edges = 0;
        for (c, cue) in self.live_cues() {
            assert_eq!(self.labels[&cue.label], c);
            assert!(cue.posts.iter().all(|s| self.trace(*s).cues.iter().any(|x| x.0 == c)));
            edges += cue.edges.len() as u64;
            if let Some(s) = &cue.strong {
                let strong: Map<u32, f32> = cue.edges.iter().filter(|e| *e.1 >= s.bar).map(|e| (*e.0, *e.1)).collect();
                assert_eq!(s.cues, strong);
            }
            assert!(cue.edges.keys().all(|o| self.cue(*o).edges.contains_key(&c)));
        }
        assert_eq!(edges, self.edge_count);
    }
}

fn keep_latest(accesses: &mut Vec<f64>) {
    if accesses.len() > MAX_ACCESSES {
        accesses.drain(..accesses.len() - MAX_ACCESSES);
    }
}
