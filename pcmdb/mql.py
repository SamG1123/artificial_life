"""MQL: Memory Query Language.

    STORE "text" [IMPORTANCE 0.8] [KIND fact] [CUES "a" "b"] [EMOTION joy]
    RECALL "partial cues" [LIMIT 5] [EMOTION joy] [RECONSTRUCT]
    ASSOCIATE "id-or-concept" "id-or-concept" [WEIGHT 0.7] [AS "relation"]
    PREDICT "current context" [LIMIT 5]
    CONSOLIDATE
    FORGET "trace-id"
    FORGET CUE "concept"
    FORGET WHERE STRENGTH < -2
    GET "trace-id"
    STATS

Keywords are case-insensitive. Quote text with spaces, or leave it unquoted
and write the keywords that follow it in UPPERCASE:
    RECALL dinner with alice LIMIT 3
"""

from __future__ import annotations

import shlex


class MQLError(ValueError):
    pass


def _options(tokens: list[str], flags: set[str], valued: set[str], multi: set[str]) -> dict:
    opts: dict = {}
    i = 0
    while i < len(tokens):
        key = tokens[i].upper()
        if key in flags:
            opts[key] = True
            i += 1
        elif key in multi:
            j = i + 1
            vals = []
            while j < len(tokens) and tokens[j].upper() not in flags | valued | multi:
                vals.append(tokens[j])
                j += 1
            opts[key] = vals
            i = j
        elif key in valued:
            if i + 1 >= len(tokens):
                raise MQLError(f"{key} needs a value")
            opts[key] = tokens[i + 1]
            i += 2
        else:
            raise MQLError(f"unexpected '{tokens[i]}'")
    return opts


def _text(rest: list[str], keywords: set[str]) -> tuple[str, list[str]]:
    """Text is the tokens up to the first UPPERCASE keyword."""
    for i, tok in enumerate(rest):
        if i > 0 and tok in keywords:
            return " ".join(rest[:i]), rest[i:]
    return " ".join(rest), []


def _num(value, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise MQLError(f"{name} must be a number, got '{value}'") from None


def execute(db, query: str) -> dict:
    try:
        lexer = shlex.shlex(query.strip(), posix=True)
        lexer.whitespace_split = True
        lexer.quotes = '"'          # apostrophes ("Luigi's") are ordinary text
        lexer.escapedquotes = '"'
        tokens = list(lexer)
    except ValueError as e:
        raise MQLError(f"cannot parse: {e}") from None
    if not tokens:
        raise MQLError("empty query")
    op, rest = tokens[0].upper(), tokens[1:]

    if op == "STORE":
        if not rest:
            raise MQLError('usage: STORE "text" [IMPORTANCE x] [KIND k] [CUES ...] [EMOTION e]')
        text, rest = _text(rest, {"IMPORTANCE", "KIND", "EMOTION", "CUES"})
        o = _options(rest, set(), {"IMPORTANCE", "KIND", "EMOTION"}, {"CUES"})
        ctx = {"emotion": o["EMOTION"]} if "EMOTION" in o else None
        mid = db.store(text, importance=_num(o.get("IMPORTANCE", 0.5), "IMPORTANCE"),
                       kind=o.get("KIND", "event"), cues=o.get("CUES"), context=ctx)
        return {"op": "STORE", "id": mid, "stored": mid is not None}

    if op == "RECALL":
        if not rest:
            raise MQLError('usage: RECALL "cues" [LIMIT n] [EMOTION e] [RECONSTRUCT]')
        text, rest = _text(rest, {"LIMIT", "EMOTION", "RECONSTRUCT"})
        o = _options(rest, {"RECONSTRUCT"}, {"LIMIT", "EMOTION"}, set())
        ctx = {"emotion": o["EMOTION"]} if "EMOTION" in o else None
        out = db.recall(text, limit=int(_num(o.get("LIMIT", 5), "LIMIT")), context=ctx,
                        reconstruct_memory=bool(o.get("RECONSTRUCT")))
        return {"op": "RECALL", **out}

    if op == "ASSOCIATE":
        if len(rest) < 2:
            raise MQLError('usage: ASSOCIATE "a" "b" [WEIGHT x] [AS "relation"]')
        o = _options(rest[2:], set(), {"WEIGHT", "AS"}, set())
        ok = db.associate(rest[0], rest[1], weight=_num(o.get("WEIGHT", 0.7), "WEIGHT"),
                          relation=o.get("AS"))
        return {"op": "ASSOCIATE", "ok": ok}

    if op == "PREDICT":
        if not rest:
            raise MQLError('usage: PREDICT "context" [LIMIT n]')
        text, rest = _text(rest, {"LIMIT"})
        o = _options(rest, set(), {"LIMIT"}, set())
        return {"op": "PREDICT", **db.predict(text, limit=int(_num(o.get("LIMIT", 5), "LIMIT")))}

    if op == "CONSOLIDATE":
        return {"op": "CONSOLIDATE", **db.consolidate()}

    if op == "FORGET":
        if not rest:
            raise MQLError('usage: FORGET "id" | FORGET CUE "x" | FORGET WHERE STRENGTH < n')
        head = rest[0].upper()
        if head == "CUE" and len(rest) == 2:
            return {"op": "FORGET", "forgotten": db.forget_cue(rest[1])}
        if head == "WHERE":
            if len(rest) != 4 or rest[1].upper() != "STRENGTH" or rest[2] != "<":
                raise MQLError("usage: FORGET WHERE STRENGTH < n")
            return {"op": "FORGET", "forgotten": db.forget_weak(_num(rest[3], "STRENGTH"))}
        if len(rest) == 1:
            return {"op": "FORGET", "forgotten": int(db.forget(rest[0]))}
        raise MQLError('usage: FORGET "id" | FORGET CUE "x" | FORGET WHERE STRENGTH < n')

    if op == "GET":
        if len(rest) != 1:
            raise MQLError('usage: GET "trace-id"')
        return {"op": "GET", "trace": db.get(rest[0])}

    if op == "STATS":
        return {"op": "STATS", **db.stats()}

    raise MQLError(f"unknown operation '{tokens[0]}'")
