//! Recovery, damage, concurrency and exactness, without Python.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use pcmdb_engine::engine::{Consolidation, Engine, Options, StoreRules};
use pcmdb_engine::graph::{label_hash, NONE};
use pcmdb_engine::op::{Body, CueVec, Store, Text};
use pcmdb_engine::recall::{Params, Query};
use pcmdb_engine::storage::Error;

const T0: f64 = 1.7e9;
const DAY: f64 = 86400.0;

struct Dir(PathBuf);

impl Dir {
    fn new() -> Dir {
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("pcmdb-test-{}-{n}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        Dir(dir)
    }
    fn files(&self, suffix: &str) -> Vec<PathBuf> {
        let mut all: Vec<PathBuf> = fs::read_dir(&self.0).unwrap().map(|e| e.unwrap().path())
            .filter(|p| p.to_str().unwrap().ends_with(suffix)).collect();
        all.sort();
        all
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as usize % n
    }
    fn unit(&mut self) -> f64 {
        self.below(1 << 20) as f64 / (1 << 20) as f64
    }
}

fn open(dir: &Path) -> Arc<Engine> {
    try_open(dir, false).unwrap()
}

fn try_open(dir: &Path, read_only: bool) -> Result<Arc<Engine>, Error> {
    let options = Options { read_only, sync_seconds: 0.5, params: Params::default() };
    Engine::open(Some(dir.into()), options)
}

fn memory_only() -> Arc<Engine> {
    Engine::open(None, Options { read_only: false, sync_seconds: 1.0, params: Params::default() }).unwrap()
}

const RULES: StoreRules =
    StoreRules { dedupe_window: 0.0, dedupe_threshold: 0.9, session_gap: 1800.0, max_traces: usize::MAX };

fn store(e: &Engine, id: u64, text: &str, now: f64, importance: f64) -> u64 {
    let cues = text.split(' ').map(|w| {
        let mut v = vec![0f32; 64];
        v[label_hash(w) as usize % 64] = 1.0;
        (w.to_string(), 4, 0.6, Some(CueVec::new(&v)))
    }).collect();
    let new = Store {
        id, created: now, importance, valence: 0.0, kind: "event".into(), sig: 1, prev: None, cues,
        order: text.split(' ').map(label_hash).collect(), facets: vec![id % 3], learning_rate: 0.2, max_pairs: 12,
        vector: Vec::new(), body: Body::New(Text { gist: text.into(), meta: "{}".into(), raw: format!("raw {text}") }),
    };
    e.store(new, &RULES).unwrap().0
}

fn query(words: &[&str], now: f64, limit: usize) -> Query {
    Query { cues: words.iter().map(|w| (w.to_string(), 1.0)).collect(), now, limit, ..Default::default() }
}

fn sleep(e: &Engine, now: f64) {
    e.consolidate(&Consolidation {
        now, raw_ttl: 7.0 * DAY, merge_threshold: 0.85, forget_threshold: -2.8, min_forget_age: DAY,
        assoc_half_life: 14.0 * DAY,
    }).unwrap();
}

/// Everything a store holds, in a form that can be compared.
fn contents(e: &Engine) -> (Vec<String>, BTreeMap<String, String>, BTreeMap<String, String>) {
    e.read().graph.check();
    let traces = e.ids().into_iter().map(|id| {
        let t = e.get(id).unwrap();
        let mut links = t.links.clone();
        links.sort_by_key(|x| x.0);
        format!("{:?}", (t.id, t.text, t.cues, t.created, t.stated, t.importance, t.accesses, links, t.prev, t.next, t.merged))
    }).collect();
    let state = e.read();
    let g = &state.graph;
    let cues = g.live_cues().map(|(_, c)| {
        (c.label.to_string(), format!("{:?}", (c.kind, c.created, c.last_seen, &c.vec, c.posts.len())))
    }).collect();
    let edges = g.live_cues().flat_map(|(_, c)| c.edges.iter().map(move |(o, w)| (format!("{} {}", c.label, g.cue(*o).label), w.to_string())));
    let mut edges: BTreeMap<String, String> = edges.collect();
    edges.insert("last".into(), format!("{:?} {:?} {}", g.last, g.last_consolidation, g.embedder));
    (traces, cues, edges)
}

const WORDS: [&str; 24] = [
    "lamp", "river", "stone", "cloud", "pepper", "violin", "harbor", "candle", "meadow", "copper", "anchor", "velvet",
    "saddle", "marble", "lantern", "orchard", "pigeon", "thunder", "basket", "cinnamon", "glacier", "whistle", "ribbon", "tunnel",
];

/// Like assert_eq, but shows only what differs.
fn same(a: &Engine, b: &Engine, what: &str) {
    let (x, y) = (contents(a), contents(b));
    for (p, q) in x.0.iter().zip(&y.0).filter(|(p, q)| p != q) {
        panic!("{what}\n{p}\n{q}");
    }
    assert_eq!(x.0.len(), y.0.len(), "{what}");
    for (p, q) in [(&x.1, &y.1), (&x.2, &y.2)] {
        let only = |p: &BTreeMap<String, String>, q: &BTreeMap<String, String>| -> Vec<String> {
            p.iter().filter(|(k, v)| q.get(*k) != Some(v)).map(|e| format!("{e:?}")).collect()
        };
        assert!(p == q, "{what}\n{:?}\n{:?}", only(p, q), only(q, p));
    }
}

/// A random mix of every change.
fn live(e: &Engine, rng: &mut Rng, steps: usize, now: &mut f64) {
    for _ in 0..steps {
        *now += [20.0, 900.0, 40000.0][rng.below(3)];
        let ids = e.ids();
        let pick = |rng: &mut Rng| ids[rng.below(ids.len())];
        let op = if ids.len() < 5 { 0 } else { rng.below(100) };
        match op {
            0..60 => {
                let mut words: Vec<&str> = (0..2 + rng.below(5)).map(|_| WORDS[rng.below(WORDS.len())]).collect();
                words.sort_unstable();
                words.dedup();
                let id = rng.below(1 << 30) as u64;
                let importance = rng.unit();
                store(e, id, &words.join(" "), *now, importance);
            }
            60..75 => {
                let q = query(&[WORDS[rng.below(24)], WORDS[rng.below(24)]], *now, 5);
                e.recall(&q, Some(0.1));
            }
            75..82 => {
                let (a, b, w) = (pick(rng), pick(rng), rng.unit());
                e.link(a, b, w).unwrap();
            }
            82..86 => {
                let (a, b) = (WORDS[rng.below(24)], WORDS[rng.below(24)]);
                e.associate((a.into(), None), (b.into(), None), rng.unit(), *now).unwrap();
            }
            86..91 => {
                e.forget(vec![pick(rng)], vec![], vec![]).unwrap();
            }
            91..94 => {
                let text = Text { gist: "changed".into(), ..Default::default() };
                e.forget(vec![], vec![WORDS[rng.below(24)].into()], vec![(pick(rng), text, vec![9])]).unwrap();
            }
            94..96 => e.compact().unwrap(),
            _ => sleep(e, *now),
        }
    }
}

#[test]
fn reopening_gives_back_exactly_what_was_in_memory() {
    for seed in 1..=12 {
        let dir = Dir::new();
        let (mut rng, mut now) = (Rng(seed * 7919), T0);
        for round in 0..3 {
            let e = open(&dir.0);
            live(&e, &mut rng, 120, &mut now);
            e.flush().unwrap(); // recalls are recorded with a delay
            // What a reader and a restart see, with and without a clean close.
            same(&e, &try_open(&dir.0, true).unwrap(), "reader");
            if round == 1 {
                e.compact().unwrap();
                same(&e, &try_open(&dir.0, true).unwrap(), "compacted");
            }
            e.close().unwrap();
            same(&e, &open(&dir.0), "reopened");
        }
    }
}

#[test]
fn a_log_cut_anywhere_loses_only_the_last_changes() {
    let dir = Dir::new();
    let e = open(&dir.0);
    for i in 0..12 {
        store(&e, i, &format!("{} {}", WORDS[i as usize], WORDS[i as usize + 1]), T0 + i as f64, 0.5);
    }
    let all = e.ids();
    e.close().unwrap();
    drop(e);
    let whole = fs::read(&dir.files(".log")[0]).unwrap();
    for cut in (0..whole.len()).step_by(7) {
        let part = Dir::new();
        fs::write(part.0.join("pcmdb.1.log"), &whole[..cut]).unwrap();
        let e = open(&part.0);
        let ids = e.ids();
        assert_eq!(ids, all[..ids.len()]);
        assert!(ids.len() * whole.len() / 12 + whole.len() / 6 >= cut, "{} of 12 at {cut}/{}", ids.len(), whole.len());
        store(&e, 99, "after crash", T0 + 100.0, 0.5);
        e.close().unwrap();
        let e = open(&part.0);
        assert_eq!(e.ids().len(), ids.len() + 1);
        assert!(part.files(".log").len() == 1 && e.take_warnings().is_empty());
    }
}

#[test]
fn a_damaged_log_keeps_everything_readable() {
    let dir = Dir::new();
    let e = open(&dir.0);
    for i in 0..20 {
        store(&e, i, &format!("{} {}", WORDS[i as usize], WORDS[i as usize + 1]), T0 + i as f64, 0.5);
    }
    e.close().unwrap();
    drop(e);
    let whole = fs::read(&dir.files(".log")[0]).unwrap();
    let mut rng = Rng(5);
    for _ in 0..60 {
        let part = Dir::new();
        let mut bad = whole.clone();
        let at = rng.below(whole.len() * 4 / 5);
        bad[at] ^= 0x55;
        let name = part.0.join("pcmdb.1.log");
        fs::write(&name, &bad).unwrap();
        let version_changed = (8..12).contains(&at);
        match try_open(&part.0, false) {
            Err(Error::Version(_)) if version_changed => assert_eq!(fs::read(&name).unwrap(), bad),
            Err(e) => panic!("{e:?}"),
            Ok(e) => {
                assert!(e.ids().len() >= 19, "lost more than one at {at}");
                assert!(!e.take_warnings().is_empty());
                let kept: Vec<_> = fs::read_dir(&part.0).unwrap().map(|e| e.unwrap().path())
                    .filter(|p| p.to_str().unwrap().contains("corrupt")).collect();
                assert!(kept.len() == 1 && fs::read(&kept[0]).unwrap() == bad);
                let before = contents(&e);
                e.close().unwrap();
                let e = open(&part.0);
                assert!(contents(&e) == before && e.take_warnings().is_empty());
            }
        }
    }
}

#[test]
fn a_damaged_snapshot_is_replaced_by_its_copy() {
    let dir = Dir::new();
    let e = open(&dir.0);
    let (mut rng, mut now) = (Rng(77), T0);
    live(&e, &mut rng, 150, &mut now);
    e.compact().unwrap();
    store(&e, 5, "since then", now + 1.0, 0.5);
    let reference = Dir::new();
    e.close().unwrap();
    for f in fs::read_dir(&dir.0).unwrap().map(|e| e.unwrap().path()).filter(|p| !p.ends_with("pcmdb.lock")) {
        fs::copy(&f, reference.0.join(f.file_name().unwrap())).unwrap();
    }
    same(&e, &open(&reference.0), "before");
    let reference = open(&reference.0);
    drop(e);
    let snap = dir.files(".snap").pop().unwrap();
    let good = fs::read(&snap).unwrap();
    for n in 0..80 {
        let mut bad = good.clone();
        match n {
            0 => bad.truncate(good.len() / 2),
            1 => bad.clear(),
            2 => bad.fill(7),
            _ => {
                let at = rng.below(good.len());
                bad[at] ^= 1 << rng.below(8);
            }
        }
        let part = Dir::new();
        for f in fs::read_dir(&dir.0).unwrap().map(|e| e.unwrap().path()).filter(|p| !p.ends_with("pcmdb.lock")) {
            fs::copy(&f, part.0.join(f.file_name().unwrap())).unwrap();
        }
        fs::write(part.0.join(snap.file_name().unwrap()), &bad).unwrap();
        let e = open(&part.0);
        same(&reference, &e, &format!("{n}"));
        e.compact().unwrap(); // heals damaged texts too
        same(&reference, &e, &format!("{n} compacted"));
        e.close().unwrap();
        let e = open(&part.0);
        same(&reference, &e, &format!("{n} reopened"));
        assert!(e.take_warnings().is_empty());
    }
}

#[test]
fn a_crash_while_writing_a_snapshot_loses_nothing() {
    // Rebuild the files as they are at each step of a snapshot.
    let dir = Dir::new();
    let e = open(&dir.0);
    let (mut rng, mut now) = (Rng(3), T0);
    live(&e, &mut rng, 80, &mut now);
    e.compact().unwrap();
    store(&e, 6, "before it", now + 1.0, 0.5);
    let copy = |from: &Path| {
        let to = Dir::new();
        for f in fs::read_dir(from).unwrap().map(|e| e.unwrap().path()) {
            if !f.ends_with("pcmdb.lock") {
                fs::copy(&f, to.0.join(f.file_name().unwrap())).unwrap();
            }
        }
        to
    };
    let old = copy(&dir.0);
    e.compact().unwrap();
    store(&e, 7, "after it", now + 2.0, 0.5);
    let before = contents(&e);
    let new = copy(&dir.0);
    let (log, snap) = (new.files(".log").pop().unwrap(), new.files(".snap").pop().unwrap());
    let put = |to: &Dir, f: &Path, name: Option<&str>| {
        fs::copy(f, to.0.join(name.unwrap_or(f.file_name().unwrap().to_str().unwrap()))).unwrap();
    };
    // Old snapshot and both logs, with a half-written new snapshot.
    let a = copy(&old.0);
    put(&a, &log, None);
    fs::write(a.0.join("pcmdb.snap.tmp"), &fs::read(&snap).unwrap()[..500]).unwrap();
    // New snapshot in place, nothing deleted yet, no second copy.
    let b = copy(&old.0);
    put(&b, &log, None);
    put(&b, &snap, None);
    for d in [a, b] {
        assert_eq!(contents(&try_open(&d.0, true).unwrap()), before);
        let e = open(&d.0);
        assert_eq!(contents(&e), before);
        assert!(e.take_warnings().is_empty());
        e.compact().unwrap();
        e.close().unwrap();
        assert_eq!(contents(&open(&d.0)), before);
        assert!(d.files(".tmp").is_empty() && d.files(".snap").len() == 1 && d.files(".log").len() == 1);
    }
}

#[test]
fn forgotten_data_leaves_every_file() {
    let dir = Dir::new();
    let e = open(&dir.0);
    let secret = store(&e, 1, "marzipan secret", T0, 0.5);
    store(&e, 2, "ordinary day", T0 + 1.0, 0.5);
    e.compact().unwrap();
    let mentions = || fs::read_dir(&dir.0).unwrap().map(|f| f.unwrap().path()).filter(|p| !p.ends_with("pcmdb.lock"))
        .filter(|p| fs::read(p).unwrap().windows(8).any(|w| w == b"marzipan")).count();
    assert_eq!(mentions(), 2);
    e.forget(vec![secret], vec!["marzipan".into()], vec![]).unwrap();
    e.flush().unwrap();
    assert_eq!(mentions(), 0);
    assert_eq!(e.ids(), [2]);
}

#[test]
fn one_writer_and_any_number_of_readers() {
    let dir = Dir::new();
    let e = open(&dir.0);
    assert!(matches!(try_open(&dir.0, false), Err(Error::Locked)));
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    std::thread::scope(|s| {
        for _ in 0..3 {
            let stop = stop.clone();
            let dir = &dir;
            s.spawn(move || {
                let mut seen = 0;
                while !stop.load(Ordering::Relaxed) {
                    let r = try_open(&dir.0, true).unwrap();
                    let ids = r.ids();
                    assert!(ids.len() >= seen, "went back from {seen} to {}", ids.len());
                    seen = ids.len();
                    for id in ids {
                        assert!(r.get(id).unwrap().text.gist.contains("entry"));
                    }
                    assert!(r.take_warnings().is_empty());
                    assert!(matches!(r.link(1, 2, 0.5), Err(Error::ReadOnly)));
                }
            });
        }
        for i in 0..400 {
            store(&e, i, &format!("entry {}", WORDS[i as usize % 24]), T0 + i as f64, 0.5);
            if i % 40 == 0 {
                e.compact().unwrap();
            }
        }
        stop.store(true, Ordering::Relaxed);
    });
    e.close().unwrap();
    assert!(matches!(e.link(1, 2, 0.5), Err(Error::Closed)));
    open(&dir.0);
}

#[test]
fn many_threads_at_once() {
    let dir = Dir::new();
    let e = open(&dir.0);
    std::thread::scope(|s| {
        for seed in 0..6u64 {
            let e = &e;
            s.spawn(move || {
                let mut rng = Rng(seed + 1);
                for i in 0..400 {
                    let words = [WORDS[rng.below(24)], WORDS[rng.below(24)]];
                    store(e, seed * 1000 + i, &format!("{} {} w{i}", words[0], words[1]), T0 + i as f64 * 3600.0, 0.5);
                    e.recall(&query(&words, T0 + 400.0 * 3600.0, 5), Some(0.1));
                    match i % 100 {
                        30 => sleep(e, T0 + 400.0 * 3600.0),
                        60 => e.compact().unwrap(),
                        90 => { e.forget(vec![seed * 1000 + i], vec![format!("w{i}")], vec![]).unwrap(); }
                        _ => {}
                    }
                }
            });
        }
    });
    e.close().unwrap();
    let before = contents(&e);
    assert_eq!(contents(&open(&dir.0)), before);
}

/// The score as DESIGN.md defines it, one memory at a time.
fn by_the_formula(e: &Engine, q: &Query) -> Vec<(u64, f64)> {
    let state = e.read();
    let (g, p) = (&state.graph, &e.options.params);
    let n = g.len() as f64;
    let mean = (g.live().map(|(_, t)| t.cues.len()).sum::<usize>() as f64 / n).max(1.0);
    let info = |c: u32| { let df = g.cue(c).posts.len() as f64; (1.0 + (n - df + 0.5) / (df + 0.5)).ln() };
    let own = |s: u32| if s == NONE { 0.0 } else {
        let t = g.trace(s);
        let tf = (p.saturation + 1.0) / (1.0 + p.saturation * (1.0 - p.length_norm + p.length_norm * t.cues.len() as f64 / mean));
        tf * q.cues.iter().filter_map(|(l, a)| Some((g.labels.get(&**l)?, a)))
            .filter(|(c, _)| t.cues.iter().any(|x| x.0 == **c)).map(|(c, a)| a * info(*c)).sum::<f64>()
    };
    let mut out: Vec<(u64, u64, f64)> = g.live().filter_map(|(s, t)| {
        let i = s as usize;
        let score = own(s) + p.share_forward * own(g.prev[i]) + p.share_back * own(g.next[i]);
        let hours = (q.now - g.stated[i]).max(60.0) / 3600.0;
        (score > 0.0).then(|| (t.id, t.seq, score + p.importance_weight * (g.importance[i] - 0.5) - p.recency_weight * hours.ln()))
    }).collect();
    out.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.1.cmp(&b.1)));
    out.into_iter().map(|x| (x.0, x.2)).collect()
}

#[test]
fn skipping_common_cues_never_changes_the_result() {
    // "user" and "said" are in most memories, so their lists are long enough to skip.
    let e = memory_only();
    let mut rng = Rng(11);
    for i in 0..30_000u64 {
        let mut words = vec!["user".to_string()];
        if rng.below(3) > 0 { words.push("said".into()); }
        if rng.below(4) == 0 { words.push(WORDS[rng.below(24)].into()); }
        for _ in 0..1 + rng.below(6) { words.push(format!("w{}", rng.below(4000))); }
        words.sort_unstable();
        words.dedup();
        let (gap, importance) = (rng.below(3) as f64 * 1500.0, rng.unit());
        store(&e, i, &words.join(" "), T0 + i as f64 * 2000.0 - gap, importance);
    }
    let now = T0 + 30_000.0 * 2000.0;
    for n in 0..150 {
        let rare = [format!("w{}", rng.below(4000)), format!("w{}", rng.below(4000))];
        let words: Vec<&str> = match n % 5 {
            0 => vec!["user"],
            1 => vec!["user", "said", &rare[0]],
            2 => vec!["said", WORDS[rng.below(24)], &rare[0], &rare[1]],
            3 => vec!["user", "said", WORDS[rng.below(24)]],
            _ => vec!["user", &rare[0], &rare[1]],
        };
        let q = query(&words, now, 50);
        let got = e.recall(&q, None);
        let want = by_the_formula(&e, &q);
        assert_eq!(got.hits.len(), want.len().min(50));
        for (h, w) in got.hits.iter().zip(&want) {
            assert!(h.id == w.0 && (h.score - w.1).abs() < 1e-9, "{words:?}: {} {} {w:?}", h.id, h.score);
        }
    }
}
