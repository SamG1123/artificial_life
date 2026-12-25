"""Retrieval on real conversations: PCMDB vs BM25 on the LoCoMo dataset.

    python -m pcmdb.bench_locomo path/to/locomo10.json

Get the file from https://github.com/snap-research/locomo (data/locomo10.json;
CC BY-NC, so it isn't included here). Each message is one memory; a question
counts as answered to the extent that its labelled evidence is retrieved.

PCMDB's ranking values were tuned on conversations 1-5. Judge changes by 6-10.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
from collections import Counter

from .db import PCMDB
from .extract import STOPWORDS, stem

DAY = 86400.0


def load(path: str) -> list[tuple[list, list]]:
    """Per conversation: [(text, time)] and [(question, evidence indexes)]."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for sample in data:
        conv, messages, index = sample["conversation"], [], {}
        n = 1
        while f"session_{n}_date_time" in conv:
            start = dt.datetime.strptime(conv[f"session_{n}_date_time"],
                                         "%I:%M %p on %d %B, %Y").timestamp()
            for j, m in enumerate(conv.get(f"session_{n}") or []):
                index[m["dia_id"]] = len(messages)
                messages.append((f"{m['speaker']}: {m['text']}", start + 30 * j))
            n += 1
        questions = [(q["question"], {index[e] for e in q["evidence"] if e in index})
                     for q in sample["qa"]]
        out.append((messages, [q for q in questions if q[1]]))
    return out


def bm25(messages, k1: float = 1.2, b: float = 0.75):
    def words(text):
        return [stem(w) for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]
    docs = [Counter(words(t)) for t, _ in messages]
    df = Counter(w for d in docs for w in d)
    sizes = [sum(d.values()) for d in docs]
    mean = sum(sizes) / len(sizes)

    def search(query):
        scores = Counter()
        for w in set(words(query)) & set(df):
            idf = math.log(1 + (len(docs) - df[w] + 0.5) / (df[w] + 0.5))
            for i, d in enumerate(docs):
                if w in d:
                    scores[i] += idf * d[w] * (k1 + 1) / (d[w] + k1 * (1 - b + b * sizes[i] / mean))
        return [i for i, _ in scores.most_common(10)]
    return search


def pcmdb(messages):
    db = PCMDB(None)
    ids = {db.store(text, now=t): i for i, (text, t) in enumerate(messages)}
    now = messages[-1][1] + DAY

    def search(query):
        hits = db.recall(query, limit=10, now=now, reinforce=False, as_dict=False).hits
        return [ids[h.id] for h in hits if h.via != "link"][:10]
    return search


def evaluate(system, conversations) -> tuple[float, float, float]:
    rows = []
    for messages, questions in conversations:
        search = system(messages)
        for question, evidence in questions:
            got = search(question)
            rows.append((bool(got) and got[0] in evidence,
                         len(evidence & set(got[:5])) / len(evidence),
                         len(evidence & set(got)) / len(evidence)))
    return tuple(sum(col) / len(rows) for col in zip(*rows))


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m pcmdb.bench_locomo")
    ap.add_argument("dataset")
    conversations = load(ap.parse_args().dataset)
    print(f"{'':28}{'hit@1':>8}{'recall@5':>10}{'recall@10':>11}")
    for part, chosen in (("tuned on (1-5)", conversations[:5]), ("held out (6-10)", conversations[5:])):
        for name, system in (("BM25", bm25), ("PCMDB", pcmdb)):
            a, b, c = evaluate(system, chosen)
            print(f"{part:18}{name:10}{a:8.3f}{b:10.3f}{c:11.3f}")


if __name__ == "__main__":
    main()
