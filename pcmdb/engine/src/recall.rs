//! PCGM: recall as a posterior over memories. See DESIGN.md for the maths.

use std::cell::RefCell;

use crate::graph::{Graph, LEAST_GAIN, NONE};
use crate::op::CueVec;
use crate::util::Map;

#[derive(Clone, Debug)]
pub struct Params {
    pub hops: usize,
    pub hop_decay: f64,
    pub max_active: usize,
    pub fuzzy_threshold: f64,
    pub fuzzy_top: usize,
    pub length_norm: f64,
    pub saturation: f64,
    pub share_forward: f64,
    pub share_back: f64,
    pub spread_weight: f64,
    pub vector_weight: f64,
    pub importance_weight: f64,
    pub recency_weight: f64,
    pub decay_d: f64,
    pub match_cues_model: (f64, f64),
    pub match_text_model: (f64, f64, f64),
    pub pool: usize,
    pub temperature: f64,
    pub hebbian_lr: f64,
    pub max_pair_cues: usize,
    pub context_weight: f64,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            hops: 2, hop_decay: 0.5, max_active: 64, fuzzy_threshold: 0.7, fuzzy_top: 3,
            length_norm: 0.2, saturation: 0.6, share_forward: 0.3, share_back: 0.1,
            spread_weight: 0.3, vector_weight: 5.0, importance_weight: 0.5, recency_weight: 0.05,
            decay_d: 0.5, match_cues_model: (-3.3, 8.0), match_text_model: (-7.9, 5.8, 10.0),
            pool: 50, temperature: 1.0, hebbian_lr: 0.2, max_pair_cues: 12, context_weight: 0.3,
        }
    }
}

/// Limits recall to some memories.
#[derive(Clone, Debug, Default)]
pub struct Filter {
    pub since: Option<f64>,
    pub until: Option<f64>,
    /// Each needs one of these facets, or (second part) the absence of a facet.
    pub all: Vec<(Vec<u64>, Option<u64>)>,
}

impl Filter {
    fn accepts(&self, g: &Graph, slot: u32) -> bool {
        let t = g.trace(slot);
        self.since.is_none_or(|x| t.created >= x)
            && self.until.is_none_or(|x| t.created <= x)
            && self.all.iter().all(|(any, absent)| {
                any.iter().any(|f| t.facets.contains(f))
                    || absent.is_some_and(|f| !t.facets.contains(&f))
            })
    }
}

#[derive(Clone, Debug, Default)]
pub struct Query {
    pub cues: Vec<(String, f64)>,
    pub context: Vec<(String, f64)>,
    /// Vectors of cues the graph doesn't know, to find similar ones.
    pub vectors: Vec<(String, Vec<f32>)>,
    pub text_vector: Vec<f32>,
    pub now: f64,
    pub limit: usize,
    pub expand: bool,
    /// Always spread activation, not only if no memory holds the cues.
    pub spread: bool,
    pub filter: Option<Filter>,
    /// Also complete the pattern, dropping cues less likely than this.
    pub complete: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Hit {
    pub slot: u32,
    pub probability: f64,
    pub score: f64,
    pub matched: Vec<(u32, f64)>,
    pub via: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Status {
    Cue,
    Supported,
    Inferred,
}

#[derive(Clone, Debug, Default)]
pub struct Recalled {
    pub query: Vec<(String, f64)>,
    pub activated: Vec<(u32, f64)>,
    pub hits: Vec<Hit>,
    pub null: f64,
    pub completed: Vec<(u32, f64, Status)>,
}

struct Candidate {
    slot: u32,
    seq: u64,
    score: f64,
    matched: f64,
    similar: f64,
}

/// Work space that is reused between recalls of a thread.
#[derive(Default)]
struct Scratch {
    own: Vec<f32>,
    touched: Vec<u32>,
    seen: Vec<u32>,
    round: u32,
}

/// The same for spreading: per cue, its activation and what it gains in a hop.
#[derive(Default)]
struct Spreading {
    act: Vec<f64>,
    gain: Vec<f64>,
    reached: Vec<u32>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::default();
    static SPREADING: RefCell<Spreading> = RefCell::default();
}

/// ln(x) for positive x, at most 2e-4 off, and quicker.
fn rough_ln(x: f64) -> f64 {
    let bits = x.to_bits();
    let exponent = (bits >> 52) as i64 - 1023;
    let m = f64::from_bits(bits & ((1 << 52) - 1) | 1023 << 52);
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    exponent as f64 * std::f64::consts::LN_2 + 2.0 * t * (1.0 + t2 * (1.0 / 3.0 + t2 / 5.0))
}

/// Keeps the best `size` candidates and the score needed to get in.
struct Best {
    size: usize,
    items: Vec<Candidate>,
    bar: f64,
}

impl Best {
    fn new(size: usize) -> Self {
        Best { size: size.max(1), items: Vec::new(), bar: f64::NEG_INFINITY }
    }
    fn order(a: &Candidate, b: &Candidate) -> std::cmp::Ordering {
        b.score.total_cmp(&a.score).then(a.seq.cmp(&b.seq))
    }
    fn push(&mut self, c: Candidate) {
        self.items.push(c);
        if self.items.len() >= self.size * 2 {
            self.trim();
        }
    }
    fn trim(&mut self) {
        if self.items.len() >= self.size {
            self.items.select_nth_unstable_by(self.size - 1, Self::order);
            self.items.truncate(self.size);
            self.bar = self.items[self.size - 1].score;
        }
    }
    fn finish(mut self) -> Vec<Candidate> {
        self.trim();
        self.items.sort_by(Self::order);
        self.items
    }
}

fn dot_plain(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0f32; 16];
    let (x, y) = (a.chunks_exact(16), b.chunks_exact(16));
    let rest: f32 = x.remainder().iter().zip(y.remainder()).map(|(p, q)| p * q).sum();
    for (p, q) in x.zip(y) {
        for i in 0..16 {
            lanes[i] += p[i] * q[i];
        }
    }
    lanes.iter().sum::<f32>() + rest
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn dot_wide(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0f32; 16];
    let (x, y) = (a.chunks_exact(16), b.chunks_exact(16));
    let rest: f32 = x.remainder().iter().zip(y.remainder()).map(|(p, q)| p * q).sum();
    for (p, q) in x.zip(y) {
        for i in 0..16 {
            lanes[i] = p[i].mul_add(q[i], lanes[i]);
        }
    }
    lanes.iter().sum::<f32>() + rest
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: the processor has the features this function needs.
        return unsafe { dot_wide(a, b) };
    }
    dot_plain(a, b)
}

fn descending(items: &mut [(u32, f64)]) {
    items.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
}

fn raise(act: &mut Vec<(u32, f64)>, c: u32, value: f64) {
    match act.iter_mut().find(|x| x.0 == c) {
        Some(x) => x.1 = x.1.max(value),
        None if value > 0.0 => act.push((c, value)),
        None => {}
    }
}

impl Graph {
    /// How much a cue tells: high for rare cues, highest for unknown ones (BM25 idf).
    fn information(&self, holders: usize) -> f64 {
        let (n, df) = (self.len() as f64, holders as f64);
        (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
    }

    fn similar_cues(&self, vector: &[f32], p: &Params) -> Vec<(u32, f64)> {
        let mut sums: Map<u32, f32> = Map::default();
        for (d, x) in vector.iter().enumerate().filter(|(_, x)| **x != 0.0) {
            for (c, y) in self.grams.get(d).into_iter().flatten() {
                *sums.entry(*c).or_default() += x * y;
            }
        }
        if self.dense_cues() {
            for (i, c) in self.live_cues() {
                if let Some(CueVec::Dense(v)) = &c.vec {
                    if v.len() == vector.len() {
                        sums.insert(i, dot(v, vector));
                    }
                }
            }
        }
        let mut found: Vec<(u32, f64)> = sums.into_iter().map(|(c, s)| (c, s as f64))
            .filter(|x| x.1 >= p.fuzzy_threshold).collect();
        descending(&mut found);
        found.truncate(p.fuzzy_top);
        found
    }

    fn dense_cues(&self) -> bool {
        self.live_cues().any(|(_, c)| matches!(c.vec, Some(CueVec::Dense(_))))
    }

    /// Map query cues onto stored cues: exact first, then similar ones.
    fn match_cues(&self, cues: &[(String, f64)], vectors: &[(String, Vec<f32>)], p: &Params) -> Vec<(u32, f64)> {
        let mut act = Vec::new();
        for (label, salience) in cues {
            if let Some(&c) = self.labels.get(&**label) {
                raise(&mut act, c, *salience);
                continue;
            }
            let similar = vectors.iter().find(|v| v.0 == *label)
                .map_or(Vec::new(), |v| self.similar_cues(&v.1, p));
            for &(c, s) in &similar {
                raise(&mut act, c, salience * s);
            }
            if similar.is_empty() && label.contains(' ') {
                for part in label.split_whitespace() {
                    if let Some(&c) = self.labels.get(part) {
                        raise(&mut act, c, salience * 0.7);
                    }
                }
            }
        }
        act
    }

    /// Spreading activation. Returns cues by activation, strongest first.
    fn spread(&self, initial: &[(u32, f64)], p: &Params) -> Vec<(u32, f64)> {
        SPREADING.with_borrow_mut(|work| {
            let Spreading { act, gain, reached } = work;
            if act.len() < self.cues.len() {
                act.resize(self.cues.len(), 0.0);
                gain.resize(self.cues.len(), 0.0);
            }
            reached.clear();
            for &(c, a) in initial {
                act[c as usize] = a;
                reached.push(c);
            }
            let mut frontier = initial.to_vec();
            let mut gained: Vec<u32> = Vec::new();
            for _ in 0..p.hops {
                for &(c, a) in &frontier {
                    // Weights are at most 1 and a cue here has a neighbour, so
                    // with less than this no gain can count.
                    if a * p.hop_decay / (1.0 + std::f64::consts::LN_2) <= LEAST_GAIN {
                        continue;
                    }
                    let cue = self.cue(c);
                    let reach = a * p.hop_decay / (1.0 + (cue.edges.len() as f64).ln_1p());
                    if reach <= LEAST_GAIN {
                        continue;
                    }
                    let edges = match &cue.strong {
                        Some(s) if s.bar as f64 <= LEAST_GAIN / reach => &s.cues,
                        _ => &cue.edges,
                    };
                    for (&n, &w) in edges {
                        let more = reach * w as f64;
                        if more > LEAST_GAIN {
                            let g = &mut gain[n as usize];
                            if *g == 0.0 {
                                gained.push(n);
                            }
                            *g += more;
                        }
                    }
                }
                if gained.is_empty() {
                    break;
                }
                frontier.clear();
                for n in gained.drain(..) {
                    let (a, g) = (&mut act[n as usize], &mut gain[n as usize]);
                    if *a == 0.0 {
                        reached.push(n);
                    }
                    *a = (*a + *g).min(1.0);
                    frontier.push((n, *g));
                    *g = 0.0;
                }
            }
            let mut out: Vec<(u32, f64)> = reached.iter().map(|&c| (c, std::mem::take(&mut act[c as usize]))).collect();
            if p.max_active > 0 && out.len() > p.max_active {
                out.select_nth_unstable_by(p.max_active - 1, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                let rest = out.split_off(p.max_active);
                // Query cues always stay active.
                out.extend(rest.into_iter().filter(|x| initial.iter().any(|i| i.0 == x.0)));
            }
            descending(&mut out);
            out
        })
    }

    fn similarities(&self, vector: &[f32]) -> Option<Vec<f32>> {
        if vector.is_empty() || self.dim != vector.len() {
            return None;
        }
        let mut out = vec![0f32; self.traces.len()];
        let threads = if self.vectors.len() < 8_000_000 { 1 } else {
            std::thread::available_parallelism().map_or(1, |n| n.get().min(8))
        };
        let rows = self.traces.len().div_ceil(threads).max(1);
        let fill = |out: &mut [f32], rows: &[f32]| {
            for (o, row) in out.iter_mut().zip(rows.chunks_exact(self.dim)) {
                *o = dot(row, vector).max(0.0);
            }
        };
        if threads == 1 {
            fill(&mut out, &self.vectors);
        } else {
            std::thread::scope(|scope| {
                for (o, r) in out.chunks_mut(rows).zip(self.vectors.chunks(rows * self.dim)) {
                    scope.spawn(move || fill(o, r));
                }
            });
        }
        Some(out)
    }

    /// The best `size` memories. Exact, but cues that nearly every memory holds
    /// are only looked up in the memories that can still make it.
    fn best(&self, used: &[(u32, f64)], context: &[(u32, f64)], q: &Query, p: &Params, size: usize)
        -> (Vec<Candidate>, bool)
    {
        let weigh = |cues: &[(u32, f64)], scale: f64| -> Vec<(u32, f64)> {
            cues.iter().map(|&(c, a)| (c, a, self.cue(c).posts.len())).filter(|x| x.2 > 0)
                .map(|(c, a, df)| (c, a * scale * self.information(df))).collect()
        };
        let mut weights = weigh(used, 1.0);
        let extra = weigh(context, p.context_weight);
        weights.sort_by_key(|w| self.cue(w.0).posts.len());

        // Every cue occurs once in a memory, so the BM25 tf part depends on length only.
        let mean = (self.cue_entries as f64 / self.len().max(1) as f64).max(1.0);
        let (b, k1) = (p.length_norm, p.saturation);
        let tf = |len: usize| (k1 + 1.0) / (1.0 + k1 * (1.0 - b + b * len as f64 / mean));
        let table: Vec<f32> = (0..256).map(|l| tf(l) as f32).collect();
        let quick_tf = |len: u16| if len < 256 { table[len as usize] } else { tf(len as usize) as f32 };
        let share = 1.0 + p.share_forward + p.share_back;
        let context_most: f64 = extra.iter().map(|x| x.1).sum::<f64>() * tf(0);
        let mut missing: f64 = weights.iter().map(|x| x.1).sum::<f64>() * tf(0) * share;

        let similar = self.similarities(&q.text_vector);
        let sim = |s: u32| similar.as_ref().map_or(0.0, |v| v[s as usize] as f64);
        let prior_by = |s: u32, ln: fn(f64) -> f64| {
            let i = s as usize;
            let hours = (q.now - self.stated[i]).max(60.0) / 3600.0;
            p.importance_weight * (self.importance[i] - 0.5) - p.recency_weight * ln(hours)
        };
        let prior = |s: u32| prior_by(s, rough_ln);
        let prior_most = p.importance_weight.abs() * 0.5 + p.recency_weight.abs() * 60f64.ln();
        let accepted = |s: u32| q.filter.as_ref().is_none_or(|f| f.accepts(self, s));
        let held = |s: u32, of: &[(u32, f64)]| -> f64 {
            if s == NONE { return 0.0 }
            self.trace(s).cues.iter().filter_map(|c| of.iter().find(|w| w.0 == c.0)).map(|w| w.1).sum()
        };
        let own_exact = |s: u32| if s == NONE { 0.0 } else {
            held(s, &weights) * tf(self.trace(s).cues.len())
        };

        SCRATCH.with_borrow_mut(|scratch| {
            let Scratch { own, touched, seen, round } = scratch;
            if own.len() < self.traces.len() {
                own.resize(self.traces.len(), 0.0);
                seen.resize(self.traces.len(), 0);
            }
            let part = |own: &[f32], s: u32| if s == NONE { 0.0 } else { own[s as usize] as f64 };
            let shared = |own: &[f32], s: u32| {
                own[s as usize] as f64 + p.share_forward * part(own, self.prev[s as usize])
                    + p.share_back * part(own, self.next[s as usize])
            };
            let mut bar = f64::NEG_INFINITY;
            let mut left: &[(u32, f64)] = &[]; // cues not added up yet
            for (n, &(c, w)) in weights.iter().enumerate() {
                let posts = &self.cue(c).posts;
                if n > 0 && similar.is_none() && posts.len() > 2000 && posts.len() > touched.len() / 2 {
                    // If memories without any cue so far can't make it, stop here.
                    let mut best = Best::new(size);
                    for &s in touched.iter() {
                        let base = shared(own, s);
                        if base + prior_most > best.bar {
                            let score = base + prior(s);
                            if score > best.bar && accepted(s) {
                                best.push(Candidate { slot: s, seq: 0, score, matched: 0.0, similar: 0.0 });
                            }
                        }
                    }
                    best.trim();
                    if missing + context_most + prior_most < best.bar - 1e-3 {
                        bar = best.bar - 1e-3;
                        left = &weights[n..];
                        break;
                    }
                }
                let w32 = w as f32;
                for &s in posts {
                    let o = &mut own[s as usize];
                    if *o == 0.0 {
                        touched.push(s);
                    }
                    *o += w32 * quick_tf(self.lengths[s as usize]);
                }
                missing -= w * tf(0) * share;
            }
            let mut slack = if left.is_empty() { 0.0 } else { missing } + context_most + 1e-3;

            *round = round.wrapping_add(1);
            if *round == 0 {
                seen.fill(0);
                *round = 1;
            }
            // First by the sums above. They miss at most `slack`, so they raise the
            // bar, and only what may still pass it gets its exact score.
            let mut rough = Best::new(size);
            rough.bar = bar;
            let mut maybe: Vec<(u32, f64)> = Vec::new();
            let mut visit = |s: u32| {
                if s == NONE || seen[s as usize] == *round {
                    return;
                }
                seen[s as usize] = *round;
                let base = shared(own, s) + p.vector_weight * sim(s);
                if base + slack + prior_most < rough.bar || self.traces[s as usize].is_none() {
                    return;
                }
                let score = base + prior(s);
                if score + slack < rough.bar || !accepted(s) {
                    return;
                }
                maybe.push((s, score));
                if base > 0.0 && score - 1e-3 > rough.bar {
                    rough.push(Candidate { slot: s, seq: 0, score: score - 1e-3, matched: 0.0, similar: 0.0 });
                }
            };
            if similar.is_some() {
                (0..self.traces.len() as u32).for_each(&mut visit);
            } else {
                for &s in touched.iter() {
                    visit(s);
                    visit(self.prev[s as usize]);
                    visit(self.next[s as usize]);
                }
            }
            rough.trim();
            maybe.retain(|x| x.1 + slack >= rough.bar);
            let unread: usize = left.iter().map(|w| self.cue(w.0).posts.len()).sum();
            if unread > 0 && maybe.len() * 300 > unread {
                // So many that adding up the rest is quicker than looking at each.
                for &(c, w) in left {
                    for &s in &self.cue(c).posts {
                        own[s as usize] += w as f32 * quick_tf(self.lengths[s as usize]);
                    }
                }
                slack = context_most + 1e-3;
                rough.items.clear(); // the same memories follow with better sums
                for (s, score) in &mut maybe {
                    *score = shared(own, *s) + p.vector_weight * sim(*s) + prior(*s);
                    if *score - 1e-3 > rough.bar {
                        rough.push(Candidate { slot: *s, seq: 0, score: *score - 1e-3, matched: 0.0, similar: 0.0 });
                    }
                }
                rough.trim();
                maybe.retain(|x| x.1 + slack >= rough.bar);
                for &(c, _) in left {
                    self.cue(c).posts.iter().for_each(|s| own[*s as usize] = 0.0);
                }
            }
            let mut best = Best::new(size);
            // Most promising first, so that the exact scores soon end the search.
            maybe.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            for (n, (s, score)) in maybe.into_iter().enumerate() {
                if n % 16 == 0 {
                    best.trim();
                }
                if score + slack < best.bar {
                    break;
                }
                let plain = held(s, &weights);
                let evidence = plain * tf(self.trace(s).cues.len())
                    + p.share_forward * own_exact(self.prev[s as usize])
                    + p.share_back * own_exact(self.next[s as usize])
                    + p.vector_weight * sim(s);
                if evidence > 0.0 {
                    // Context (mood, negation) only re-ranks memories that match anyway.
                    let context = held(s, &extra) * tf(self.trace(s).cues.len());
                    best.push(Candidate {
                        slot: s, seq: self.trace(s).seq, score: evidence + context + prior_by(s, f64::ln),
                        matched: plain, similar: sim(s),
                    });
                }
            }
            for s in touched.drain(..) {
                own[s as usize] = 0.0;
            }
            (best.finish(), similar.is_some())
        })
    }

    pub fn recall(&self, q: &Query, p: &Params) -> Recalled {
        // The strongest query cue counts fully; the others keep their ratio.
        let top = q.cues.iter().map(|c| c.1).fold(0.0, f64::max);
        let top = if top > 0.0 { top } else { 1.0 };
        let query: Vec<(String, f64)> = q.cues.iter().map(|(c, v)| (c.clone(), v / top)).collect();
        let direct = self.match_cues(&query, &q.vectors, p);
        let held = direct.iter().any(|x| !self.cue(x.0).posts.is_empty());
        let act = if q.spread || q.complete.is_some() || !held {
            self.spread(&direct, p)
        } else {
            let mut own = direct.clone();
            descending(&mut own);
            own
        };
        // If nothing holds the cues themselves, follow their associations.
        let used: Vec<(u32, f64)> = if held {
            direct.clone()
        } else {
            act.iter().map(|&(c, a)| (c, a * p.spread_weight)).collect()
        };
        let context = self.match_cues(&q.context, &q.vectors, p);
        let (pool, with_text) = self.best(&used, &context, q, p, p.pool.max(q.limit));

        let mut out = Recalled { query, null: 1.0, ..Default::default() };
        if let Some(first) = pool.first() {
            let matched = pool.iter().map(|c| c.matched).fold(0.0, f64::max);
            let similar = pool.iter().map(|c| c.similar).fold(0.0, f64::max);
            let p_match = self.match_probability(&out.query, matched, with_text.then_some(similar), p);
            let share = |c: &Candidate| ((c.score - first.score) / p.temperature.max(1e-6)).exp();
            let total: f64 = pool.iter().map(share).sum();
            out.null = 1.0 - p_match;
            for c in pool.iter().take(q.limit) {
                let cues = &self.trace(c.slot).cues;
                let matched: Vec<(u32, f64)> = act.iter().copied()
                    .filter(|a| cues.iter().any(|x| x.0 == a.0) && used.iter().any(|u| u.0 == a.0)).collect();
                let via = if !matched.is_empty() { "cue" }
                    else if !with_text || c.similar < 0.3 { "temporal" } else { "meaning" };
                out.hits.push(Hit {
                    slot: c.slot, probability: share(c) * p_match / total, score: c.score, matched, via,
                });
            }
        }
        if q.expand {
            self.follow_links(&mut out.hits, q);
        }
        if let Some(least) = q.complete {
            out.completed = self.complete(&out, &act[..act.len().min(20)], &direct, least);
        }
        out.activated = act;
        out.activated.truncate(20);
        out
    }

    fn follow_links(&self, hits: &mut Vec<Hit>, q: &Query) {
        let mut extra: Vec<Hit> = Vec::new();
        for h in hits.iter().filter(|h| h.probability >= 0.1) {
            for &(o, w) in &self.trace(h.slot).links {
                if hits.iter().any(|x| x.slot == o) || q.filter.as_ref().is_some_and(|f| !f.accepts(self, o)) {
                    continue;
                }
                let probability = h.probability * w * 0.5;
                match extra.iter_mut().find(|x| x.slot == o) {
                    Some(x) => x.probability = x.probability.max(probability),
                    None => extra.push(Hit { slot: o, probability, score: 0.0, matched: Vec::new(), via: "link" }),
                }
            }
        }
        extra.sort_by(|a, b| b.probability.total_cmp(&a.probability));
        extra.truncate((q.limit / 2).max(1));
        hits.append(&mut extra);
    }

    /// P(some memory matches): how much of the query's information the best
    /// memory accounts for. A share, so it doesn't drift as the store grows.
    fn match_probability(&self, query: &[(String, f64)], matched: f64, similar: Option<f64>, p: &Params) -> f64 {
        let total: f64 = query.iter().map(|(label, a)| {
            a * self.information(self.labels.get(&**label).map_or(0, |c| self.cue(*c).posts.len()))
        }).sum();
        let coverage = if total > 0.0 { (matched / total).min(1.0) } else { 0.0 };
        let x = match similar {
            None => p.match_cues_model.0 + p.match_cues_model.1 * coverage,
            Some(s) => p.match_text_model.0 + p.match_text_model.1 * coverage + p.match_text_model.2 * s,
        };
        1.0 / (1.0 + (-x).exp())
    }

    /// What is likely to become relevant next. Returns memories, cues and the recall.
    pub fn predict(&self, q: &Query, p: &Params) -> (Vec<Hit>, Vec<(u32, f64)>, Recalled) {
        let q5 = Query { limit: 5, expand: false, spread: true, ..q.clone() };
        let result = self.recall(&q5, p);
        let mut scores: Vec<(u32, f64)> = Vec::new();
        let mut add = |s: u32, x: f64| match scores.iter_mut().find(|y| y.0 == s) {
            Some(y) => y.1 += x,
            None => scores.push((s, x)),
        };
        for h in &result.hits {
            let mut next = self.next[h.slot as usize];
            for depth in 1..=2 {
                if next == NONE {
                    break;
                }
                add(next, h.probability * 0.7f64.powi(depth));
                next = self.next[next as usize];
            }
            for &(o, w) in &self.trace(h.slot).links {
                add(o, h.probability * w * 0.5);
            }
        }
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        scores.truncate(q.limit);
        let hits = scores.into_iter().map(|(slot, s)| Hit {
            slot, probability: s.min(1.0), score: 0.0, matched: Vec::new(), via: "predicted",
        }).collect();
        let known = self.match_cues(&result.query, &q.vectors, p);
        let cues = result.activated.iter().copied()
            .filter(|a| !known.iter().any(|k| k.0 == a.0)).take(q.limit * 2).collect();
        (hits, cues, result)
    }

    /// Pattern completion: which cues most likely made up the recalled memory.
    ///
    /// A noisy-OR of trace evidence, the cue's share of the posterior given that
    /// some memory matched, and associative evidence, its spreading activation
    /// scaled by the chance that a memory matched at all.
    fn complete(&self, r: &Recalled, act: &[(u32, f64)], given: &[(u32, f64)], least: f64)
        -> Vec<(u32, f64, Status)>
    {
        let hits: Vec<&Hit> = r.hits.iter().filter(|h| h.via != "link").collect();
        let Some(first) = hits.first() else { return Vec::new() };
        let matched = (1.0 - r.null).max(1e-9);
        let mut marginal: Vec<(u32, f64)> = Vec::new();
        for h in &hits {
            for &(c, s) in &self.trace(h.slot).cues {
                let x = h.probability * (s as f64).min(1.0);
                match marginal.iter_mut().find(|m| m.0 == c) {
                    Some(m) => m.1 += x,
                    None => marginal.push((c, x)),
                }
            }
        }
        marginal.iter_mut().for_each(|m| m.1 = (m.1 / matched).min(1.0));
        for &(c, a) in act {
            let by_association = a.min(1.0) * matched;
            match marginal.iter_mut().find(|m| m.0 == c) {
                Some(m) => m.1 = 1.0 - (1.0 - m.1) * (1.0 - by_association),
                None => marginal.push((c, by_association)),
            }
        }
        let top = &self.trace(first.slot).cues;
        let mut out: Vec<(u32, f64, Status)> = marginal.into_iter().filter_map(|(c, p)| {
            let status = if given.iter().any(|g| g.0 == c) { Status::Cue }
                else if top.iter().any(|t| t.0 == c) { Status::Supported } else { Status::Inferred };
            (p >= least || status == Status::Cue).then_some((c, p, status))
        }).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }

    /// A memory's strongest cues.
    pub fn top_cues(&self, slot: u32, count: usize) -> Vec<u32> {
        let mut cues = self.trace(slot).cues.to_vec();
        cues.sort_by(|a, b| b.1.total_cmp(&a.1));
        cues.iter().take(count).map(|c| c.0).collect()
    }
}
