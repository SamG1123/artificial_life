"""Cue extraction: turn text into a sparse set of weighted cues.

``CueExtractor`` is fast and offline (regex + stopwords + a small emotion
lexicon) so it can run on every event. PCMDB accepts any other callable
with the same signature: ``text -> {label: (kind, salience)}``.
"""

from __future__ import annotations

import re
import time

STOPWORDS = frozenset("""
a about above after again against all also am an and any are aren as at be because been
before being below between both but by can cannot could couldn did didn do does doesn doing
don down during each else even ever every few for from further get gets got had hadn has
hasn have haven having he her here hers herself him himself his how however i if in into is
isn it its itself just let lets like ll made make many may me might mine more most much must
my myself need no nor not now of off often on once one only or other ought our ours ourselves
out over own please quite rather re really said same say says she should shouldn so some
something such than that the their theirs them themselves then there these they thing things
this those though through to too under until up upon us use used using ve very want wants was
wasn way we well were weren what whatever when where whether which while who whom whose why
will with within without won would wouldn yes yet you your yours yourself yourselves ok okay
hey hi hello thanks thank sure maybe going go goes went know think tell told today now just
still able actually again already always another anything around back came come comes done
doesnt dont didnt im ive id youre youve thats theres its isnt wasnt cant wont user me
""".split())

EMOTIONS = {
    "happy": "joy", "glad": "joy", "joy": "joy", "excited": "joy", "love": "joy",
    "loved": "joy", "great": "joy", "awesome": "joy", "fun": "joy", "proud": "joy",
    "sad": "sadness", "unhappy": "sadness", "lonely": "sadness", "miss": "sadness",
    "cried": "sadness", "upset": "sadness", "disappointed": "sadness",
    "angry": "anger", "mad": "anger", "annoyed": "anger", "frustrated": "anger",
    "hate": "anger", "furious": "anger",
    "scared": "fear", "afraid": "fear", "worried": "fear", "anxious": "fear",
    "nervous": "fear", "stressed": "fear", "panic": "fear",
    "surprised": "surprise", "shocked": "surprise", "wow": "surprise",
    "bored": "boredom", "tired": "fatigue", "exhausted": "fatigue",
}
POSITIVE = {"joy", "surprise"}
NEGATIVE = {"sadness", "anger", "fear", "fatigue", "boredom"}

_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_'\-]*|\d+(?:[.:/]\d+)*")
_ARTIFACT = re.compile(r"(?:https?://\S+)|(?:[A-Za-z]:\\[^\s\"']+)|(?:[\w\-]+\.(?:py|md|txt|json|csv|pdf|docx|xlsx|pptx|exe|html|js|ts|png|jpg)\b)")
_QUOTED = re.compile(r"[\"“]([^\"”]{2,60})[\"”]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


TIME_WORDS = frozenset("""morning afternoon evening night tonight yesterday tomorrow
monday tuesday wednesday thursday friday saturday sunday weekend""".split())


def _undouble(w: str) -> str:
    """jogg -> jog, debugg -> debug (but fall, miss, buzz stay)."""
    if len(w) > 3 and w[-1] == w[-2] and w[-1] not in "lsz" and w[-1] not in "aeiou":
        return w[:-1]
    return w


def stem(word: str) -> str:
    """Very light stemmer. The same function runs on stored text and on
    queries, so the forms only need to be consistent, not linguistic."""
    w = word.lower().strip("'-")
    if w.endswith("'s"):
        w = w[:-2]
    if w in TIME_WORDS:
        return w
    if w.endswith("s") and w[:-1] in TIME_WORDS:
        return w[:-1]
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 6 and w.endswith("ing"):
        return _undouble(w[:-3])
    if len(w) > 4 and w.endswith("ed") and not w.endswith("eed"):
        return _undouble(w[:-2])
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def normalize_label(text: str) -> str:
    return " ".join(stem(t) for t in text.lower().split() if t)


def make_gist(text: str, limit: int = 160) -> str:
    text = " ".join((text or "").split())
    if not text:
        return ""
    first = _SENTENCE_END.split(text, maxsplit=1)[0]
    if len(first) > limit:
        first = first[: limit - 1].rsplit(" ", 1)[0] + "…"
    return first


def time_cues(ts: float) -> dict[str, tuple[str, float]]:
    """Time-of-day and weekday cues, so 'Monday morning' can cue a memory."""
    t = time.localtime(ts)
    hour = t.tm_hour
    part = ("night" if hour < 5 else "morning" if hour < 12
            else "afternoon" if hour < 17 else "evening" if hour < 22 else "night")
    day = time.strftime("%A", t).lower()
    return {part: ("time", 0.25), day: ("time", 0.25)}


class CueExtractor:
    """Heuristic extractor. Returns ``{label: (kind, salience)}``."""

    def __init__(self, max_cues: int = 16):
        self.max_cues = max_cues

    def __call__(self, text: str) -> dict[str, tuple[str, float]]:
        return self.extract(text)

    def extract(self, text: str) -> dict[str, tuple[str, float]]:
        text = text or ""
        cues: dict[str, tuple[str, float]] = {}

        def add(label: str, kind: str, sal: float) -> None:
            label = label.strip()
            if not label or len(label) < 2:
                return
            old = cues.get(label)
            if old is None or sal > old[1]:
                cues[label] = (kind, min(1.0, sal))
            elif old is not None:
                cues[label] = (old[0], min(1.0, old[1] + 0.1))   # repeated mention

        consumed = text
        for m in _ARTIFACT.finditer(text):
            add(m.group(0).lower().rstrip(".,)"), "artifact", 0.9)
            consumed = consumed.replace(m.group(0), " ")
        for m in _QUOTED.finditer(consumed):
            add(normalize_label(m.group(1)), "entity", 0.9)

        # Capitalised runs are likely names ("Visual Studio Code", "Alice").
        for sentence in _SENTENCE_END.split(consumed):
            tokens = _TOKEN.findall(sentence)
            run: list[str] = []
            def capital(j: int) -> bool:
                return (0 <= j < len(tokens) and tokens[j][:1].isupper()
                        and tokens[j].lower() not in STOPWORDS)

            for i, tok in enumerate(tokens + [""]):
                # The first word of a sentence is capitalised anyway, so it
                # counts as a name only if the next word is capitalised too.
                if capital(i) and (i > 0 or capital(i + 1)):
                    run.append(tok)
                    continue
                if run:
                    label = normalize_label(" ".join(run))
                    if label in TIME_WORDS:
                        add(label, "time", 0.5)
                        run = []
                        continue
                    add(label, "entity", 1.0 if len(run) > 1 else 0.85)
                    if len(run) > 1:
                        for part in run:
                            if part.lower() not in STOPWORDS:
                                add(stem(part), "entity", 0.5)
                    run = []

        for tok in _TOKEN.findall(consumed):
            low = tok.lower()
            if low in EMOTIONS:
                add(EMOTIONS[low], "emotion", 0.7)
                continue
            if tok[0].isdigit():
                if len(tok) >= 2 or ":" in tok:
                    add(low, "number", 0.4)
                continue
            if low in STOPWORDS or len(low) < 3:
                continue
            label = stem(low)
            if label in STOPWORDS or len(label) < 3:
                continue
            if label in TIME_WORDS:
                add(label, "time", 0.5)
            elif label not in cues:
                add(label, "keyword", 0.6)
            else:
                add(label, cues[label][0], cues[label][1])

        ranked = sorted(cues.items(), key=lambda kv: kv[1][1], reverse=True)
        return dict(ranked[: self.max_cues])


def valence_of(cues: dict[str, tuple[str, float]]) -> float:
    pos = sum(s for l, (k, s) in cues.items() if k == "emotion" and l in POSITIVE)
    neg = sum(s for l, (k, s) in cues.items() if k == "emotion" and l in NEGATIVE)
    if pos == neg == 0:
        return 0.0
    return max(-1.0, min(1.0, (pos - neg) / (pos + neg)))
