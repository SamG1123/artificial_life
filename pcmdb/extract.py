"""Cue extraction: turn text into a sparse set of weighted cues.

``CueExtractor`` is fast and offline (regex + stopwords + a small emotion
lexicon) so it can run on every event. PCMDB accepts any other callable
with the same signature: ``text -> {label: (kind, salience)}``.
"""

from __future__ import annotations

import hashlib
import re
import time
import unicodedata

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

# Python's \w leaves out combining marks, which Hindi, Arabic, Thai... words need.
_MARKS = "".join(re.escape(chr(c)) for c in range(0x300, 0x10000)
                 if unicodedata.category(chr(c)) in ("Mn", "Mc"))
_TOKEN = re.compile(rf"[^\W\d_][\w{_MARKS}'\-]*|\d+(?:[.:/]\d+)*")
# Scripts written without spaces: Thai, Lao, Burmese, Khmer, Japanese, Chinese.
_UNSPACED = "\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_RUNS = re.compile(f"[{_UNSPACED}]+|[^{_UNSPACED}]+")
_HAS_UNSPACED = re.compile(f"[{_UNSPACED}]")
_ARTIFACT = re.compile(r"(?:https?://\S+)|(?:[A-Za-z]:\\[^\s\"']+)|(?:[\w\-]+\.(?:py|md|txt|json|csv|pdf|docx|xlsx|pptx|exe|html|js|ts|png|jpg)\b)")
_WORD = re.compile(rf"(?:[^\W_]|[{_MARKS}])+")
_QUOTED = re.compile(r"[\"“]([^\"”]{2,60})[\"”]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


# "not" is a cue of its own, so "allergic" and "not allergic" stay different.
NEGATION = "not"
NEGATIONS = frozenset("""not no never none nobody nothing neither nor cannot without
dont didnt doesnt isnt wasnt cant wont
nicht kein keine nie pas jamais non não nunca não niet не нет никогда ні nie
नहीं मत لا ليس لم لن לא 不 没 沒 無""".split())

# Words that can be added or left out without changing what a sentence says.
FILLER = frozenset("""a an the again also just please really very so ok okay now still
already quite rather well hey hi hello thanks thank""".split())


def is_negation(token: str) -> bool:
    low = token.lower()
    return low in NEGATIONS or low.endswith("n't")


TIME_WORDS = frozenset("""morning afternoon evening night tonight yesterday tomorrow
monday tuesday wednesday thursday friday saturday sunday weekend""".split())


def clean_text(text) -> str:
    """Text that can always be written as UTF-8: split emoji halves are joined,
    stray ones replaced."""
    text = str(text or "")
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def tokenize(text: str) -> list[str]:
    """Words and numbers. Runs of unspaced scripts become overlapping pairs of
    characters, the usual way to index them without a dictionary."""
    out: list[str] = []
    for tok in _TOKEN.findall(text):
        if tok.isascii() or not _HAS_UNSPACED.search(tok):
            out.append(tok)
            continue
        for run in _RUNS.findall(tok):
            if _HAS_UNSPACED.match(run) and len(run) > 2:
                out += [run[i:i + 2] for i in range(len(run) - 1)]
            else:
                out.append(run)
    return out


def _prepare(text: str) -> str:
    return unicodedata.normalize("NFC", clean_text(text)).replace("\u2019", "'")


def _too_short(label: str) -> bool:
    return len(label) < 3 and label.isascii()       # "巴黎" and "дом" are full words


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
    return " ".join(stem(t) for t in _prepare(text).lower().split() if t)


def statement_shape(text: str, cues: dict[str, float], tags: list[str] | None = None
                    ) -> tuple[list[str], str]:
    """What the bare cue set loses: the order of the cues, and every other word.

    Returns ``(order, sig)``. ``order`` lists the cues by first mention. ``sig``
    hashes the remaining words that carry meaning ("not", "from", "to", words
    over the cue limit, repeats) plus explicit tags. Two traces are the same
    statement only if both agree (``CueGraph.same_statement``).
    """
    parts = {p for label in cues for p in _WORD.findall(label)} | set(cues)
    order: list[str] = []
    rest: list[str] = []
    seen: set[str] = set()
    for tok in tokenize(_prepare(text)):
        low = tok.lower()
        if is_negation(low):
            rest.append(NEGATION)
            continue
        if low in FILLER:
            continue
        label = EMOTIONS.get(low) or (low if low in parts else stem(low))
        if label in parts and label not in seen:
            seen.add(label)
            order.append(label)
        else:
            rest.append(label)
    key = " ".join(rest) + "|" + " ".join(sorted(tags or []))
    return order, hashlib.blake2b(key.encode("utf-8"), digest_size=8).hexdigest()


def mentions(text: str, phrase: str) -> bool:
    """True if *text* contains *phrase* as whole words, ignoring word endings."""
    text, phrase = _prepare(text).lower(), _prepare(phrase).lower().strip()
    if _HAS_UNSPACED.search(phrase):
        return phrase in text
    words, target = _WORD.findall(text), _WORD.findall(phrase)
    if not target:
        return False
    n = len(target)
    for a, b in ((words, target), ([stem(w) for w in words], [stem(w) for w in target])):
        if any(a[i:i + n] == b for i in range(len(a) - n + 1)):
            return True
    return False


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

    def __init__(self, max_cues: int = 64):
        self.max_cues = max_cues

    def __call__(self, text: str) -> dict[str, tuple[str, float]]:
        return self.extract(text)

    def extract(self, text: str) -> dict[str, tuple[str, float]]:
        text = _prepare(text)
        cues: dict[str, tuple[str, float]] = {}

        def add(label: str, kind: str, sal: float) -> None:
            label = label.strip()
            if not label or (len(label) < 2 and label.isascii() and kind != "number"):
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
            tokens = tokenize(sentence)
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

        for tok in tokenize(consumed):
            low = tok.lower()
            if is_negation(low):
                cues[NEGATION] = ("negation", 0.4)
                continue
            if low in EMOTIONS:
                add(EMOTIONS[low], "emotion", 0.7)
                continue
            if tok[0].isdigit():
                add(low, "number", 0.4)
                continue
            if low in STOPWORDS or _too_short(low):
                continue
            label = stem(low)
            if label in STOPWORDS or _too_short(label):
                continue
            if label in TIME_WORDS:
                add(label, "time", 0.5)
            elif label not in cues:
                add(label, "keyword", 0.6)
            else:
                add(label, cues[label][0], cues[label][1])

        ranked = sorted(cues.items(), key=lambda kv: kv[1][1], reverse=True)
        kept = dict(ranked[: self.max_cues])
        if NEGATION in cues and NEGATION not in kept:     # never crowded out
            kept.popitem()
            kept[NEGATION] = cues[NEGATION]
        return kept


def valence_of(cues: dict[str, tuple[str, float]]) -> float:
    pos = sum(s for l, (k, s) in cues.items() if k == "emotion" and l in POSITIVE)
    neg = sum(s for l, (k, s) in cues.items() if k == "emotion" and l in NEGATIVE)
    if pos == neg == 0:
        return 0.0
    return max(-1.0, min(1.0, (pos - neg) / (pos + neg)))
