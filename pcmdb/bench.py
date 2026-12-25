"""Small synthetic benchmark: PCMDB recall vs plain vector retrieval.

    python -m pcmdb.bench [--memories 300] [--queries 300] [--seed 7]

Each memory combines a person, an activity, a place, an object and a day.
Queries give only part of it (2 attributes), sometimes with a typo. The
baseline embeds each full memory text and the query with the same offline
embedder and ranks by cosine similarity, which is what a basic vector-RAG
store does. A second PCMDB run keeps no text at all (pure PCGM mode).

Synthetic data favours neither side on purpose, but it is not a substitute
for real conversation logs; treat the numbers as a sanity check.
"""

from __future__ import annotations

import argparse
import random
import time

import numpy as np

from .db import PCMDB
from .embed import HashEmbedder

PEOPLE = ["Alice", "Bob", "Priya", "Kofi", "Mei", "Lucas", "Fatima", "Diego", "Hana", "Omar",
          "Sofia", "Ivan", "Zara", "Noah", "Aiko", "Mateo", "Leila", "Arjun", "Elena", "Tariq"]
ACTIVITIES = ["played chess", "cooked pasta", "went hiking", "watched a film", "fixed a bike",
              "painted a mural", "studied calculus", "planted tomatoes", "built a robot",
              "practised guitar", "wrote a poem", "baked bread", "repaired a laptop",
              "went swimming", "learned pottery"]
PLACES = ["the library", "the riverside park", "Luigi's cafe", "the community garden",
          "the old warehouse", "the beach", "the rooftop", "the museum", "the gym", "the market"]
OBJECTS = ["a red umbrella", "a camera", "a thermos of tea", "a map", "a sketchbook",
           "a drone", "a basket of figs", "a telescope", "a notebook", "a speaker"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def typo(word: str, rng: random.Random) -> str:
    if len(word) < 5:
        return word
    i = rng.randrange(2, len(word) - 1)
    return word[:i] + word[i + 1:] if rng.random() < 0.5 else word[:i] + word[i] + word[i:]


def make_data(n: int, rng: random.Random):
    mems, seen = [], set()
    while len(mems) < n:
        m = {"person": rng.choice(PEOPLE), "activity": rng.choice(ACTIVITIES),
             "place": rng.choice(PLACES), "object": rng.choice(OBJECTS), "day": rng.choice(DAYS)}
        key = tuple(m.values())
        if key in seen:
            continue
        seen.add(key)
        m["text"] = (f"{m['person']} and I {m['activity']} at {m['place']} on {m['day']}; "
                     f"{m['person']} brought {m['object']}.")
        mems.append(m)
    return mems


def make_queries(mems, n: int, rng: random.Random):
    queries = []
    attrs = ["person", "activity", "place", "object", "day"]
    tries = 0
    while len(queries) < n and tries < n * 50:
        tries += 1
        target = rng.randrange(len(mems))
        a, b = rng.sample(attrs, 2)
        va, vb = mems[target][a], mems[target][b]
        matches = [i for i, m in enumerate(mems) if m[a] == va and m[b] == vb]
        if len(matches) != 1:
            continue                       # the cue must identify one memory
        words = f"{va} {vb}".split()
        noisy = rng.random() < 0.4
        if noisy:
            j = max(range(len(words)), key=lambda k: len(words[k]))
            words[j] = typo(words[j], rng)
        queries.append({"text": " ".join(words), "target": target, "typo": noisy})
    return queries


def evaluate(rank_fn, queries):
    r1 = r5 = 0
    by = {True: [0, 0], False: [0, 0]}
    for q in queries:
        ranked = rank_fn(q["text"])
        hit1 = bool(ranked) and ranked[0] == q["target"]
        r1 += hit1
        r5 += q["target"] in ranked[:5]
        by[q["typo"]][0] += hit1
        by[q["typo"]][1] += 1
    n = len(queries)
    return {"recall@1": r1 / n, "recall@5": r5 / n,
            "recall@1 clean": by[False][0] / max(1, by[False][1]),
            "recall@1 typo": by[True][0] / max(1, by[True][1])}


def run(n_mem: int = 300, n_q: int = 300, seed: int = 7) -> dict:
    rng = random.Random(seed)
    mems = make_data(n_mem, rng)
    queries = make_queries(mems, n_q, rng)
    emb = HashEmbedder()
    t0 = 1_700_000_000.0
    results = {}

    # Baseline: vector retrieval over full texts.
    mat = np.stack([emb.encode(m["text"]) for m in mems])
    results["vector (full text)"] = evaluate(
        lambda q: list(np.argsort(-(mat @ emb.encode(q)))[:5]), queries)

    for label, kwargs in (("PCMDB", {}), ("PCMDB, pure PCGM (no text)", {"raw_ttl": 0, "keep_gist": False})):
        db = PCMDB(None, embedder=emb, dedupe_window=0, session_gap=0, **kwargs)
        id_to_idx = {}
        for i, m in enumerate(mems):
            id_to_idx[db.store(m["text"], now=t0 + i * 3600, add_time_cues=False)] = i
        now = t0 + (n_mem + 24) * 3600
        start = time.perf_counter()
        res = evaluate(lambda q: [id_to_idx[h.id] for h in
                                  db.recall(q, limit=5, now=now, reinforce=False, as_dict=False).hits
                                  if h.via == "cue"], queries)
        res["ms/query"] = (time.perf_counter() - start) * 1000 / len(queries)
        res["stored text chars"] = sum(len(t["raw"] or "") + len(t["gist"]) for t in map(db.get, db.ids()))
        results[label] = res
    return {"memories": n_mem, "queries": len(queries), "results": results}


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m pcmdb.bench")
    ap.add_argument("--memories", type=int, default=300)
    ap.add_argument("--queries", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    out = run(a.memories, a.queries, a.seed)
    print(f"{out['memories']} memories, {out['queries']} partial-cue queries (40% with a typo)\n")
    cols = ["recall@1", "recall@5", "recall@1 clean", "recall@1 typo"]
    print(f"{'system':30s}" + "".join(f"{c:>16s}" for c in cols))
    for name, r in out["results"].items():
        print(f"{name:30s}" + "".join(f"{r[c]:16.3f}" for c in cols))
    for name, r in out["results"].items():
        if "ms/query" in r:
            print(f"{name}: {r['ms/query']:.2f} ms/query, {r['stored text chars']} chars of text kept")


if __name__ == "__main__":
    main()
