# PCMDB: Probabilistic Cognitive Memory Database

> Traditional databases store data. Vector databases retrieve similar data.
> PCMDB tries to *reconstruct* information through associative, probabilistic recall.

This package has two layers. They are kept apart on purpose, so the original
research idea (PCGM) is not lost inside the database engineering (PCMDB).

**No LLM anywhere in the package.** Storing, recalling, predicting and
reconstructing are all done with graph algorithms and probability. An LLM is a
*consumer* of PCMDB: the agent reads what PCMDB returns and writes the prose.
A test (`test_pcmdb_does_not_depend_on_an_llm`) keeps it that way.

| Layer | File | What it is |
|---|---|---|
| **PCGM**: Probabilistic Cue Graph Memory | `engine/src/graph.rs`, `recall.rs` | The research core. Memories are sparse sets of weighted cues in a graph. Recall ranks them by the evidence of the cues and of their neighbours in time; reconstruction is probabilistic pattern completion. No storage, no I/O. `pcgm.py` and `scoring.py` hold the same maths in readable Python; a test checks that both give the same results on random stores. |
| **PCMDB**: Probabilistic Cognitive Memory Database | `engine/src/engine.rs`, `storage.rs`, `op.rs`; `db.py`, `extract.py`, `reconstruct.py`, `mql.py`, `server.py` | The database around the core: its own storage engine, cue extraction, thread safety, consolidation, readable reconstruction output, the Memory Query Language (MQL) and an HTTP server. |

## 1. PCGM: the original idea

> Don't store complete memories and fetch them by similarity. Store sparse,
> high-value cues and their weighted relations, then reconstruct the memory
> probabilistically from partial information.

### Data model

- **Cue**: a normalized label (`"alice"`, `"pizza"`, `"joy"`, `"monday"`) with a kind
  (entity, keyword, artifact, number, emotion, time, tag, negation) and a document frequency.
- **Trace** (one memory): a set of `cue -> salience` (0..1) with a time stamp, an
  importance, an access history and, optionally, a short gist. A trace does **not**
  need its original text: in pure PCGM mode (`raw_ttl = 0`) the text is never kept.
- **Statement shape**: a cue set can't tell "Alice owes Bob" from "Bob owes Alice", so a
  trace also keeps the order of its cues and a hash of the words they don't cover
  ("not", "from", "to"). Two traces count as the same statement only if the hashes match
  and one order is contained in the other: added detail merges, a replaced or moved
  word doesn't.
- **Cue–cue associations**: symmetric weights learned by Hebbian co-occurrence:
  `w += lr * s_i * s_j * (1 - w)`, so weights stay in [0, 1).
- **Trace–trace links**: temporal (`prev` / `next` within a session) and explicit
  (`ASSOCIATE`).

### Recall: from partial cues to a probability over memories

1. **Cue matching.** Query cues are matched exactly, or fuzzily by embedding
   similarity (typos, inflections, or synonyms when a semantic embedder is present).
2. **Evidence.** For memory `m`, `E(m) = tf(m) · Σ_c a(c) · I(c)` over the matched cues.
   `I(c) = ln(1 + (N − n_c + ½) / (n_c + ½))` is the information in cue `c`, so rare cues
   count more, and `tf(m) = (k+1) / (1 + k(1 − b + b·|m|/mean))` favours focused memories.
   This is BM25, the log-odds of relevance under a probabilistic model.
3. **Time links.** What was said just before or after is part of the same episode, so
   evidence is shared: `S(m) = E(m) + 0.3·E(prev) + 0.1·E(next)`. An answer is found
   through its question. Such hits are marked `temporal`.
4. **Meaning.** With a sentence model, `5 · cos(query, text)` is added (hits marked
   `meaning`). Not in pure PCGM mode, because a vector gives away much of the text.
5. **Association.** If no memory holds the cues themselves, activation spreads along
   cue–cue edges for `H` hops with decay `D` and an ACT-R-style *fan* penalty,
   `a_n += a_c · w_cn · D / (1 + ln(1 + fan_c))`, and the cues reached stand in for them.
6. **Prior.** Small terms for importance and for how recently something was *stated*, so
   a newer version of a fact beats the older one. Being recalled often does not count.
7. **Null hypothesis.** `P(some memory matches)` is a logistic function of *coverage*:
   the share of the query's information that the best memory accounts for (plus text
   similarity, if available). It is a share, so it doesn't drift as the store grows.
   The best 50 memories split that probability by a softmax over `S`.
8. **Context.** Mood and negation cues only re-rank memories the query already matched.
   They can't cause a recall, unless the query text is empty.
9. **Testing effect.** A memory that is recalled confidently gets an access time stamp.
   This adds to its *strength* (ACT-R base level `ln Σ_j (t_now − t_j)^−d`, importance and
   repetitions), which decides what is forgotten.

#### What the measurements say

On LoCoMo (10 real multi-session conversations, 1,977 questions with labelled evidence),
tuned on conversations 1–5 and measured on 6–10 (`python -m pcmdb.bench_locomo`):

| Held-out conversations | hit@1 | recall@5 | recall@10 |
|---|---|---|---|
| BM25 | 0.332 | 0.533 | 0.612 |
| PCMDB | 0.368 | 0.580 | 0.670 |
| PCMDB with MiniLM sentence vectors | 0.385 | 0.608 | 0.693 |

- **Time links** give most of the gain: 0.62 to 0.67–0.68 in recall@10.
- **Spreading activation and access-based recency did not help ranking**, so they are
  used only for association, completion, prediction and forgetting.
- **Knowing when nothing matches** (held out): it reports a match for 73% of answerable
  questions, 19% of unanswerable look-alikes and 8% of off-topic ones. With MiniLM: 87%,
  28% and 0%. With all 5,882 messages in one store, off-topic goes to 17% (MiniLM 7%).

The questions were not answered by a language model, so this measures retrieval only.

### Reconstruction: pattern completion

Given the recall posterior, PCGM works out which cues the remembered event most
likely contained. Two independent kinds of evidence are combined with a noisy-OR:

- **Trace evidence:** the cue's marginal under the posterior, given that some
  memory matched: `P_trace(c) = Σ_m P(m|cues) · s(m,c) / (1 − P(null))`.
  A cue that several likely memories share scores high, even if none of them
  is certain.
- **Associative evidence:** the cue's spreading activation, scaled by the chance
  that any memory matched: `P_assoc(c) = a(c) · (1 − P(null))`.

`P(c | cues) = 1 − (1 − P_trace(c)) · (1 − P_assoc(c))`

Each cue is labelled `cue` (given in the query), `supported` (in the most likely
trace) or `inferred` (filled in from other traces or from associations), as a
person fills gaps in a memory with what usually goes with it. Once consolidation
has dropped a memory's text, a description is assembled from the completed cues.

### Prediction

`PREDICT` recalls from the current context, then follows temporal successors
("what usually happened next") and spreads activation to cues that are associated
with the context but were not mentioned (anticipated cues).

## 2. PCMDB: the database built around PCGM

| Operation | What it does |
|---|---|
| `STORE` | Extract cues from the text plus context (emotion, time of day, weekday), add a trace, link it in time, apply Hebbian learning. Near-duplicates within a few minutes reinforce the old trace instead of adding a new one. |
| `RECALL` | PCGM recall. `RECONSTRUCT` adds pattern completion: a probability for every cue of the remembered event, each marked supported or inferred. |
| `ASSOCIATE` | Link two memories (trace ids) or two concepts (cue labels). |
| `CONSOLIDATE` | Sleep-time maintenance: decay associations, drop old raw text (memory becomes cue-only), merge near-duplicate traces, forget weak memories, prune orphan cues. |
| `FORGET` | By id, by cue ("forget everything about X", which also searches the stored text), or below a strength threshold. |
| `PREDICT` | Anticipate memories and cues that are likely to matter next. |

### Storage engine

PCMDB is its own database. The engine (`engine/`) is written in Rust with only the
standard library; PyO3 connects it to Python. It keeps the graph in memory and the texts
on disk. A store is a directory:

| File | Contents |
|---|---|
| `pcmdb.N.log` | Every change since snapshot N, in order. Each record has a length and a CRC-32. |
| `pcmdb.N.snap` | The whole graph and all texts, as they were when log N began. |
| `pcmdb.N.snap.bak` | A second copy of the snapshot. |
| `pcmdb.lock` | Held by the one process that may write. The system releases it after a crash. |

- **One way to change.** A change is an *operation* (`op.rs`). It is appended to the log and
  then applied to the graph by the same code that replays the log after a restart, so a
  reopened store equals the one that was closed.
- **Durability.** A change is in the log when the call returns, so killing the process loses
  nothing that was stored. It is forced to disk within `autosave_seconds` (default 1; 0 =
  before the call returns), which bounds what a power cut can take. Recalls strengthen
  memories in batches, up to about a second later.
- **Snapshots** are written in the background once the log outgrows the last one. Recalls go
  on; writers wait while the graph part is written (about 0.2 s at 50,000 memories, 4 s at a
  million). Older files are deleted only when the new one is complete.
- **Damage.** A half-written last record is cut off. A damaged record is skipped and the file
  kept as `*.corrupt-<time>`. A damaged snapshot is replaced by its second copy.
- **`FORGET`** is on disk when it returns, and a new snapshot without the data is started at
  once; `flush()` and `close()` wait until no file holds it. `*.corrupt-` files are not
  cleaned: delete those by hand. Files are not encrypted.
- **Readers.** Other processes can open a store with `read_only=True`; they see it as it was
  at that moment. The MQL shell does this by itself while the agent runs.

**Finding the best memories fast.** Recall is exact, but doesn't score everything. Cues are
read from rare to common. As soon as memories without any of the cues read so far can't
reach the top 50, however well the remaining ones match, those remaining lists are used only
for the candidates (the *MaxScore* idea). A test compares the result with the plain formula.

`cargo run --release --example scale -- DIR COUNT` measures it on synthetic memories (natural
word frequencies; "user" in half of them and time cues in all, which is a hard case):

| | 50,000 | 1,000,000 |
|---|---|---|
| store, median | 0.03 ms | 0.04 ms |
| recall, median / 95% | 1.3 / 2.8 ms | 8.5 / 39 ms |
| recall with associated cues, median / 95% | 1.8 / 3.7 ms | 24 / 59 ms |
| open | about 1 s | about 20 s |

These are the engine alone. From Python, cue extraction adds about 0.3 ms to a store. A
million memories take about 1.7 GB of RAM. With a sentence model, texts are compared one by one
with SIMD and several threads; there is no approximate index.

**Several users.** `python -m pcmdb.server` serves PCMDB over HTTP. An API key decides
which store a request reaches, and every user has a separate directory. It speaks plain HTTP,
so put a TLS proxy in front of it before exposing it to a network. Within one store,
`where={"kind": ..., "<metadata key>": ...}`, `since` and `until` limit a recall.

**Forgetting.** An ordinary memory (importance 0.5) that is never recalled is forgotten
by `CONSOLIDATE` after about 15 months; from importance 0.8 it is kept. Change
`forget_threshold` to keep memories for longer. Above `max_traces` (a million) the weakest go.

### Memory lifecycle

```
experience ─STORE─▶ trace (cues + gist + raw text)
                       │  CONSOLIDATE after raw_ttl
                       ▼
                 trace (cues + gist)  ── merged with near-duplicates
                       │  strength decays without use
                       ▼
                    forgotten
```

## 3. How the agent uses it

- `MemorySystem` stores conversations, episodes, facts, preferences, self-notes and
  knowledge triples in PCMDB, alongside the older memory stores.
- `CognitiveBrain` adds an "associative recall" section to the decision and
  planning prompts. It sends the current emotion as a context cue, which gives
  mood-congruent recall.
- Sleep and dream cycles run `CONSOLIDATE`.
- `python -m pcmdb` opens an MQL shell on the agent's memory store.
- `PCMDB_ENABLED=0` switches it off.

## 4. Research directions still open

- **Schema formation:** turn cue cliques that recur in many traces into abstract
  "schema" memories.
- **Role-aware cue extraction** (agent, action, object, place) instead of a flat cue set, still without an LLM (e.g. dependency parsing).
- **Unspaced scripts:** Chinese, Japanese and Thai are indexed as pairs of characters; a word
  segmenter would be more precise.
- **Approximate index** for sentence vectors, once stores with a sentence model pass a few hundred thousand memories.
- **Shorter pauses** for writers while a snapshot is written, and faster opening of very large stores.
- **Benchmarks** against RAG, GraphRAG and MemGPT on real conversation logs.
  `python -m pcmdb.bench_locomo` compares retrieval with BM25; answers written by an LLM
  are not measured yet. `python -m pcmdb.bench` has a small synthetic comparison against vector retrieval.
