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
| **PCGM**: Probabilistic Cue Graph Memory | `pcgm.py` | The research core. Memories are sparse sets of weighted cues in a graph. Recall is spreading activation plus Bayesian scoring (done in bulk by `scoring.py`); reconstruction is probabilistic pattern completion. No storage, no I/O. |
| **PCMDB**: Probabilistic Cognitive Memory Database | `db.py`, `mql.py`, `reconstruct.py`, `extract.py`, `lock.py` | The database around the core: cue extraction, persistence, thread safety, consolidation, readable reconstruction output, and the Memory Query Language (MQL). |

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
2. **Spreading activation.** Activation flows along cue–cue edges for `H` hops, with
   decay `D` per hop and an ACT-R-style *fan* penalty (a cue linked to everything
   carries less information): `a_n += a_c * w_cn * D / (1 + ln(1 + fan_c))`.
3. **Bayesian scoring.** Each candidate trace `m` gets a log posterior
   `log P(m | cues) = log P(m) + Σ_c a(c) · log(1 + λ · P(c|m) / P(c))`
   - `P(c|m)`: the cue's normalized salience in the trace.
   - `P(c)`: the cue's background probability (document frequency), so rare cues count more.
   - `λ = α/(1-α)`: Jelinek–Mercer smoothing. A cue the trace lacks adds nothing, instead of zeroing the score.
   - `log P(m)`: the memory's prior, from ACT-R base-level activation
     `B = ln Σ_j (t_now - t_j)^-d` over past accesses, plus importance. Memories
     that are recent, used often or important are more likely.
4. **Null hypothesis.** A "no matching memory" option competes in the softmax, so the
   posterior is calibrated: weak cues give a high `null_probability`
   ("I don't remember") instead of a confident wrong answer.
5. **Context.** Mood and negation cues only re-rank memories the query already
   matched, sharing out `1 − P(null)`. They can't cause a recall by themselves, unless
   the query text is empty and context is all there is to go on.
6. **Testing effect.** A memory that is recalled confidently gets an access time
   stamp, which strengthens it, as recall does in people.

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

Storage is a JSON snapshot, an `.npz` file of cue vectors and an append-only log
(`pcmdb.log`). A normal save appends only what changed, one line at a time. The log
is folded into a new snapshot by `CONSOLIDATE`, by `FORGET`, and when it outgrows the
snapshot. On start the snapshot is loaded and the log replayed; a line cut short by a
crash is dropped. Saves are throttled, so a crash can lose the last few seconds.
That's enough for one agent's memory (tens of thousands of traces).
The graph and index are kept in plain dicts so a backend can be swapped later.

**Safety.** One process at a time can write to a store (`lock.py`); others can open it
with `read_only=True`, which the MQL shell does by itself while the agent runs. Each
good start copies the store to `pcmdb.json.bak`. A damaged `pcmdb.json` is renamed to
`pcmdb.json.corrupt-<time>` and the backup is used. `FORGET` is saved at once and
purges the backup as well, but not a `.corrupt-` file: delete those by hand.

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
- **ANN index** (FAISS / HNSW) for cue matching once there are more than about 50k cues.
- **Graph backend** (Neo4j / Memgraph) behind the same interface.
- **Benchmarks** against RAG, GraphRAG and MemGPT on real conversation logs.
  `python -m pcmdb.bench` has a small synthetic comparison against vector retrieval.
