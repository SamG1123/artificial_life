//! Speed and size at scale: cargo run --release --example scale -- DIR COUNT
//!
//! Synthetic memories with word frequencies as in natural language (Zipf), the
//! cue "user" in half of them and time cues in all.

use std::time::Instant;

use pcmdb_engine::engine::{Consolidation, Engine, Options, StoreRules};
use pcmdb_engine::graph::label_hash;
use pcmdb_engine::op::{Body, CueVec, Store, Text};
use pcmdb_engine::recall::{Params, Query};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Word 0 is the most common; about 300,000 words in all.
    fn word(&mut self) -> usize {
        (300_000f64.powf(self.next()) * 20.0 - 20.0) as usize
    }
}

fn text(rng: &mut Rng) -> Vec<String> {
    let mut words: Vec<String> = (0..4 + (rng.next() * 9.0) as usize).map(|_| format!("word{}", rng.word())).collect();
    if rng.next() < 0.5 { words.push("user".into()); }
    words.push(["morning", "afternoon", "evening", "night"][(rng.next() * 4.0) as usize].into());
    words.push(["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"][(rng.next() * 7.0) as usize].into());
    words.sort_unstable();
    words.dedup();
    words
}

fn vector(label: &str) -> CueVec {
    let mut v = vec![0f32; 512];
    let b = label.as_bytes();
    for w in b.windows(3) {
        v[label_hash(std::str::from_utf8(w).unwrap()) as usize % 512] += 0.35;
    }
    CueVec::new(&v)
}

fn percentiles(mut ms: Vec<f64>) -> String {
    ms.sort_by(f64::total_cmp);
    let at = |q: f64| ms[((ms.len() - 1) as f64 * q) as usize];
    format!("p50 {:.2}  p95 {:.2}  p99 {:.2}  max {:.2} ms", at(0.5), at(0.95), at(0.99), at(1.0))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (dir, count): (&str, usize) = (&args[1], args[2].parse().unwrap());
    let options = Options { read_only: false, sync_seconds: 1.0, params: Params::default() };
    let e = Engine::open(Some(dir.into()), options.clone()).unwrap();
    let rules = StoreRules { dedupe_window: 600.0, dedupe_threshold: 0.9, session_gap: 1800.0, max_traces: usize::MAX };
    let (mut rng, mut now) = (Rng(42), 1.7e9);
    let begin = Instant::now();
    let mut store_ms = Vec::with_capacity(count);
    for i in 0..count as u64 {
        now += if rng.next() < 0.1 { 7200.0 } else { 30.0 };
        let words = text(&mut rng);
        let body = Text { gist: words.join(" "), meta: String::new(), raw: format!("{} and what else was said", words.join(" ")) };
        let new: Vec<bool> = { let s = e.read(); words.iter().map(|w| !s.graph.labels.contains_key(&**w)).collect() };
        let store = Store {
            id: i, created: now, importance: rng.next() * 0.7, valence: 0.0, kind: "event".into(), sig: label_hash(&words[0]) as u64,
            order: words.iter().map(|w| label_hash(w)).collect(),
            cues: words.iter().zip(new).map(|(w, n)| (w.clone(), 4, 0.6, n.then(|| vector(w)))).collect(),
            facets: vec![i % 1000], prev: None, learning_rate: 0.2, max_pairs: 12, vector: Vec::new(), body: Body::New(body),
        };
        let t = Instant::now();
        e.store(store, &rules).unwrap();
        store_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    e.flush().unwrap();
    println!("{count} memories in {:.1} s; store {}", begin.elapsed().as_secs_f64(), percentiles(store_ms));

    let ask = |rng: &mut Rng| {
        let mut words: Vec<String> = text(rng).into_iter().take(5).collect();
        if rng.next() < 0.5 { words.push("user".into()); }
        Query { cues: words.into_iter().map(|w| (w, 1.0)).collect(), now: 1.8e9, limit: 5, expand: true, ..Default::default() }
    };
    for spread in [false, true] {
        let mut ms = Vec::new();
        for _ in 0..500 {
            let q = Query { spread, ..ask(&mut rng) };
            let t = Instant::now();
            std::hint::black_box(e.recall(&q, None));
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        println!("recall{} {}", if spread { " with associated cues" } else { "" }, percentiles(ms));
    }
    let common = Query { cues: vec![("user".into(), 1.0), ("morning".into(), 1.0)], now: 1.8e9, limit: 5, ..Default::default() };
    let t = Instant::now();
    e.recall(&common, None);
    println!("recall by common cues only {:.2} ms", t.elapsed().as_secs_f64() * 1e3);
    for threads in [1, 4, 8] {
        let t = Instant::now();
        std::thread::scope(|s| for n in 0..threads {
            let (e, ask) = (&e, &ask);
            s.spawn(move || { let mut rng = Rng(n + 9); for _ in 0..200 { std::hint::black_box(e.recall(&ask(&mut rng), Some(0.5))); } });
        });
        println!("{threads} threads: {:.0} recalls/s", threads as f64 * 200.0 / t.elapsed().as_secs_f64());
    }
    // How long recalls wait while a snapshot is written and memories consolidate.
    let done = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|s| {
        let (e, done, ask) = (&e, &done, &ask);
        s.spawn(move || {
            let t = Instant::now();
            e.compact().unwrap();
            println!("snapshot {:.2} s", t.elapsed().as_secs_f64());
            let t = Instant::now();
            for now in [now, now + 86400.0] {
                let r = e.consolidate(&Consolidation { now, raw_ttl: 7.0 * 86400.0, merge_threshold: 0.85, forget_threshold: -2.8, min_forget_age: 86400.0, assoc_half_life: 14.0 * 86400.0 });
                println!("{:?}", r.unwrap());
            }
            println!("two consolidations {:.2} s", t.elapsed().as_secs_f64());
            let t = Instant::now();
            e.forget(vec![5], vec!["word77".into()], vec![]).unwrap();
            println!("forget {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
            done.store(true, std::sync::atomic::Ordering::Relaxed);
        });
        let (mut rng, mut ms) = (Rng(77), Vec::new());
        while !done.load(std::sync::atomic::Ordering::Relaxed) {
            let q = ask(&mut rng);
            let t = Instant::now();
            std::hint::black_box(e.recall(&q, None));
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        println!("recall meanwhile {}", percentiles(ms));
    });
    let t = Instant::now();
    e.close().unwrap();
    println!("close {:.2} s; {:?}", t.elapsed().as_secs_f64(), e.stats());
    drop(e);
    let t = Instant::now();
    let e = Engine::open(Some(dir.into()), options).unwrap();
    println!("open {:.2} s, {} memories", t.elapsed().as_secs_f64(), e.ids().len());
    #[cfg(windows)]
    {
        let out = std::process::Command::new("tasklist").args(["/fi", &format!("PID eq {}", std::process::id()), "/fo", "csv", "/nh"]).output().unwrap();
        println!("memory {}", String::from_utf8_lossy(&out.stdout).trim());
    }
}
