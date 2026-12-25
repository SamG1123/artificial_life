import math
import random
import time

import numpy as np
import pytest

from pcmdb import Cue, CueGraph, HashEmbedder, PCMDB, MQLError, PCMDBLocked, PCMDBReadOnly, Trace, mql
from pcmdb.extract import CueExtractor, stem
from pcmdb.types import CUE_KINDS

DAY = 86400.0
T0 = 1_700_000_000.0

MEMORIES = [
    "Had pizza with Alice at Luigi's on Friday evening, she was really happy.",
    "Alice recommended the book Dune to me.",
    "Fixed the bug in brain.py where Visual Studio Code kept crashing.",
    "The user told me their sister Priya lives in Mumbai and works as a doctor.",
    "Went jogging in the park on Saturday morning.",
    "Bob and I debugged the Groq rate limit issue in task_agent.py.",
]


@pytest.fixture
def db():
    d = PCMDB(None)
    d.ids = [d.store(m, now=T0 + i * 600) for i, m in enumerate(MEMORIES)]
    return d


def top(result):
    return result["hits"][0]


# ── extraction ───────────────────────────────────────────────────

def test_extractor_finds_entities_artifacts_emotions_and_time():
    cues = CueExtractor()("Had pizza with Alice at Luigi's on Friday evening in brain.py, so happy.")
    assert cues["alice"][0] == "entity"
    assert cues["brain.py"][0] == "artifact"
    assert cues["joy"][0] == "emotion"
    assert cues["friday"][0] == "time"
    assert "pizza" in cues
    assert "with" not in cues


def test_stemmer_is_consistent():
    assert stem("jogging") == stem("jogged") == "jog"
    assert stem("meetings") == "meeting"
    assert stem("evening") == "evening"


# ── STORE / RECALL ───────────────────────────────────────────────

def test_partial_cue_recalls_the_right_memory(db):
    now = T0 + DAY
    assert top(db.recall("doctor in Mumbai", now=now))["id"] == db.ids[3]
    assert top(db.recall("Luigi", now=now))["id"] == db.ids[0]
    assert top(db.recall("debugging groq", now=now))["id"] == db.ids[5]


def test_fuzzy_cue_matches_typos(db):
    assert top(db.recall("Priyaa mumbay", now=T0 + DAY))["id"] == db.ids[3]


def test_unknown_topic_returns_no_memory(db):
    r = db.recall("quantum chromodynamics lecture", now=T0 + DAY)
    assert r["hits"] == [] or r["null_probability"] > 0.9


def test_ambiguous_cue_splits_probability(db):
    r = db.recall("Alice", now=T0 + DAY, limit=2)
    ids = {h["id"] for h in r["hits"] if h["via"] == "cue"}
    assert {db.ids[0], db.ids[1]} <= ids
    assert r["hits"][0]["probability"] < 0.8


def test_probabilities_are_a_distribution(db):
    r = db.recall("Alice pizza", now=T0 + DAY, limit=10)
    total = sum(h["probability"] for h in r["hits"] if h["via"] != "link") + r["null_probability"]
    assert total == pytest.approx(1.0, abs=1e-6)


def test_spreading_activation_reaches_indirect_cue():
    d = PCMDB(None)
    d.store("Priya is a cardiologist.", now=T0)
    d.store("Priya lives in Mumbai.", now=T0 + 7200)
    d.store("Mumbai monsoon flooded the streets.", now=T0 + 14400)
    r = d.recall("cardiologist", now=T0 + DAY, as_dict=False)
    activated = dict(r.activated)
    assert "priya" in activated and activated["priya"] > 0


def test_importance_and_recency_raise_the_prior():
    d = PCMDB(None)
    old = d.store("Meeting with the design team about the logo.", now=T0, importance=0.3)
    new = d.store("Meeting with the design team about the website.", now=T0 + 20 * DAY, importance=0.9)
    r = d.recall("design team meeting", now=T0 + 21 * DAY)
    assert top(r)["id"] == new
    assert d.strength(new, T0 + 21 * DAY) > d.strength(old, T0 + 21 * DAY)


def test_mood_congruent_recall_with_context():
    d = PCMDB(None)
    happy = d.store("Walked by the river with Sam.", now=T0, context={"emotion": "joy"})
    sad = d.store("Walked by the river alone.", now=T0 + 7200, context={"emotion": "sadness"})
    def ask(mood):
        return top(d.recall("river walk", now=T0 + DAY, context={"emotion": mood}, reinforce=False))["id"]

    assert ask("joy") == happy
    assert ask("sadness") == sad


def test_recent_near_duplicate_reinforces_instead_of_duplicating():
    d = PCMDB(None)
    a = d.store("Opened Chrome and searched for pywinauto docs.", now=T0)
    b = d.store("Opened Chrome and searched for pywinauto docs.", now=T0 + 30)
    assert a == b
    assert d.stats()["traces"] == 1
    assert len(d.get(a)["accesses"]) == 2


def test_text_without_cues_is_not_stored():
    assert PCMDB(None).store("ok so yes", now=T0) is None


def test_recall_reinforces_confident_hits(db):
    before = len(db.get(db.ids[3])["accesses"])
    db.recall("doctor in Mumbai", now=T0 + DAY)
    assert len(db.get(db.ids[3])["accesses"]) == before + 1


# ── ASSOCIATE / PREDICT ──────────────────────────────────────────

def test_associate_traces_adds_link_hits(db):
    db.associate(db.ids[1], db.ids[4], weight=0.9)
    r = db.recall("Dune book", now=T0 + DAY)
    linked = [h for h in r["hits"] if h["via"] == "link"]
    assert linked and linked[0]["id"] == db.ids[4]


def test_associate_concepts_spreads_activation():
    d = PCMDB(None)
    d.store("Kofi plays the violin.", now=T0)
    d.associate("violin", "orchestra", weight=0.9)
    r = d.recall("orchestra", now=T0 + DAY, as_dict=False)
    assert "violin" in dict(r.activated)


def test_predict_follows_temporal_sequence():
    d = PCMDB(None)
    for day in range(3):
        base = T0 + day * DAY
        d.store("Woke up and made coffee.", now=base, importance=0.4)
        d.store("Checked email and Slack messages.", now=base + 900)
    d.dedupe_window = 0
    pred = d.predict("making coffee", now=T0 + 4 * DAY)
    assert pred["memories"]
    assert "email" in pred["memories"][0]["gist"].lower()


# ── CONSOLIDATE / FORGET ─────────────────────────────────────────

def test_consolidation_drops_text_but_recall_still_works(db):
    stats = db.consolidate(now=T0 + 10 * DAY)
    assert stats["text_dropped"] == len(MEMORIES)
    r = db.recall("doctor in Mumbai", now=T0 + 10 * DAY)
    assert top(r)["id"] == db.ids[3]
    assert top(r)["raw"] is None and top(r)["gist"]


def test_pure_pcgm_mode_keeps_no_text():
    d = PCMDB(None, raw_ttl=0, keep_gist=False)
    mid = d.store("Priya lives in Mumbai and works as a doctor.", now=T0)
    t = d.get(mid)
    assert t["raw"] is None and t["gist"] == ""
    rec = d.recall("Mumbai doctor", now=T0 + DAY, reconstruct_memory=True)
    assert top(rec)["id"] == mid
    assert "mumbai" in rec["reconstruction"]["memory"].lower()
    assert rec["reconstruction"]["source"] == "pcgm"


def test_consolidation_forgets_weak_old_memories_but_keeps_important():
    d = PCMDB(None)
    weak = d.store("Saw a grey pigeon on the windowsill.", now=T0, importance=0.2)
    keep = d.store("The user's birthday is on 14 March.", now=T0, importance=0.9)
    stats = d.consolidate(now=T0 + 120 * DAY)
    assert stats["forgotten"] >= 1
    assert d.get(weak) is None
    assert d.get(keep) is not None


def test_consolidation_merges_near_duplicates():
    d = PCMDB(None, dedupe_window=0)
    a = d.store("Ran the pytest suite for the artificial life project.", now=T0)
    b = d.store("Ran the pytest suite for the artificial life project again.", now=T0 + DAY)
    stats = d.consolidate(now=T0 + 2 * DAY)
    assert stats["merged"] == 1
    remaining = [x for x in (a, b) if d.get(x)]
    assert len(remaining) == 1 and d.get(remaining[0])["merged"] == 2


def test_forget_cue_removes_every_memory_about_it(db):
    assert db.forget_cue("Alice") == 2
    assert all(h["id"] not in db.ids[:2] for h in db.recall("Alice pizza", now=T0 + DAY)["hits"])


def test_forget_by_id_repairs_temporal_chain(db):
    db.forget(db.ids[2])
    assert db.get(db.ids[1])["next"] == db.ids[3]
    assert db.get(db.ids[3])["prev"] == db.ids[1]


# ── reconstruction (mathematical, no LLM) ────────────────────────

def test_reconstruction_marginals_follow_the_posterior(db):
    rec = db.recall("doctor in Mumbai", now=T0 + DAY, reconstruct_memory=True)["reconstruction"]
    assert rec["source"] == "pcgm" and rec["trace"] == db.ids[3]
    cues = {c["label"]: c for c in rec["cues"]}
    assert cues["mumbai"]["status"] == "cue"
    assert cues["priya"]["status"] == "supported"
    assert cues["priya"]["probability"] > 0.5
    assert all(0.0 <= c["probability"] <= 1.0 for c in rec["cues"])


def test_reconstruction_from_cues_alone_after_text_is_gone():
    d = PCMDB(None, raw_ttl=0, keep_gist=False)
    d.store("Priya lives in Mumbai and works as a doctor.", now=T0)
    rec = d.recall("Mumbai doctor", now=T0 + DAY, reconstruct_memory=True)["reconstruction"]
    assert rec["memory"].startswith("A memory involving")
    assert "priya" in rec["supported"]


def test_pattern_completion_infers_associated_cues():
    d = PCMDB(None)
    d.store("Priya is a cardiologist.", now=T0)
    for i in range(3):
        d.store(f"Priya and Arjun went to the hospital together, visit {i}.", now=T0 + (i + 1) * DAY)
    d.associate("cardiologist", "hospital", weight=0.9)
    rec = d.recall("the cardiologist", now=T0 + 5 * DAY, reconstruct_memory=True)["reconstruction"]
    statuses = {c["label"]: c["status"] for c in rec["cues"]}
    assert statuses.get("cardiologist") == "cue"
    assert statuses.get("hospital") == "inferred"
    assert "hospital" in rec["memory"]


def test_weak_cues_reconstruct_nothing(db):
    rec = db.recall("quantum chromodynamics", now=T0 + DAY, reconstruct_memory=True)["reconstruction"]
    assert rec["memory"] == "" and rec["cues"] == []


def test_pcmdb_does_not_depend_on_an_llm():
    import pathlib
    import pcmdb

    src = pathlib.Path(pcmdb.__file__).parent
    banned = ("groq", "openai", "anthropic", "llm(", "chat.completions")
    for f in src.glob("*.py"):
        text = f.read_text(encoding="utf-8").lower()
        for word in banned:
            assert word not in text, f"{f.name} mentions {word}"


# ── persistence / MQL ────────────────────────────────────────────

def test_persistence_round_trip(tmp_path):
    d = PCMDB(str(tmp_path))
    mid = d.store("Priya lives in Mumbai and works as a doctor.", now=T0)
    d.associate("mumbai", "india", 0.8)
    d.close()
    d2 = PCMDB(str(tmp_path))
    assert d2.stats()["traces"] == 1
    assert top(d2.recall("doctor Mumbai", now=T0 + DAY))["id"] == mid
    assert "india" in dict(d2.recall("mumbai", now=T0 + DAY, as_dict=False).activated)


def test_mql_operations(db):
    r = mql(db, 'STORE "Kofi taught me chess openings" IMPORTANCE 0.9 KIND lesson CUES chess kofi')
    assert r["stored"]
    assert db.get(r["id"])["kind"] == "lesson"
    assert mql(db, 'RECALL "chess" LIMIT 2')["hits"][0]["id"] == r["id"]
    assert mql(db, 'ASSOCIATE "chess" "strategy" WEIGHT 0.8')["ok"]
    assert "memories" in mql(db, 'PREDICT "chess"')
    assert mql(db, "STATS")["traces"] == len(MEMORIES) + 1
    assert mql(db, f'FORGET "{r["id"]}"')["forgotten"] == 1
    assert mql(db, 'FORGET CUE "alice"')["forgotten"] == 2
    assert mql(db, "forget where strength < -100")["forgotten"] == 0
    # Uses the real clock, so these 2023-dated test memories get forgotten.
    assert mql(db, "CONSOLIDATE")["forgotten"] == len(MEMORIES) - 2


def test_mql_unquoted_text(db):
    r = mql(db, "STORE Kofi taught me chess openings IMPORTANCE 0.9")
    assert db.get(r["id"])["importance"] == 0.9
    hits = mql(db, "recall chess openings with kofi LIMIT 1")["hits"]
    assert hits[0]["id"] == r["id"]


def test_mql_apostrophes_in_text(db):
    r = mql(db, "STORE Ate at Luigi's with Mei's brother IMPORTANCE 0.7")
    assert r["stored"] and db.get(r["id"])["importance"] == 0.7
    assert "luigi" in db.get(r["id"])["cues"]
    result = mql(db, "RECALL Luigi's LIMIT 2")
    assert "luigi" in result["query_cues"]
    assert all("luigi" in dict(h["matched"]) for h in result["hits"] if h["via"] == "cue")


def test_mql_errors(db):
    for bad in ["", "DANCE", 'RECALL "x" LIMIT', 'STORE "x" IMPORTANCE high', "FORGET WHERE AGE > 3"]:
        with pytest.raises(MQLError):
            mql(db, bad)


# ── statements that share cues but say different things ──────────

DIFFERENT = [
    ("I am allergic to peanuts", "I am not allergic to peanuts"),
    ("I am allergic to peanuts", "I\u2019m allergic to peanuts, aren't I? No, I don't think so"),
    ("The meeting room is 4", "The meeting room is 7"),
    ("Alice owes Bob money", "Bob owes Alice money"),
    ("My friend Alice owes Bob money", "My friend Bob owes Alice money"),
    ("Flew from Paris to London", "Flew to Paris from London"),
]
LONG = ("Quarterly planning workshop covered budget hiring roadmap marketing logistics "
        "warehouse suppliers insurance training catering parking security cleaning {}")


@pytest.mark.parametrize("a, b", DIFFERENT + [(LONG.format("zebra"), LONG.format("walrus"))])
@pytest.mark.parametrize("gap", [5, DAY])
def test_different_statements_are_never_merged(a, b, gap):
    d = PCMDB(None)
    ids = {d.store(a, now=T0, add_time_cues=False), d.store(b, now=T0 + gap, add_time_cues=False)}
    assert len(ids) == 2
    assert d.consolidate(now=T0 + 2 * DAY)["merged"] == 0
    assert {d.get(i)["raw"] for i in ids} == {a, b}


def test_negation_is_a_cue_but_does_not_match_on_its_own():
    d = PCMDB(None)
    d.store("I am not allergic to peanuts", now=T0)
    assert d.get(d.ids()[0])["cues"]["not"] > 0
    assert d.recall("why not", now=T0 + 60)["hits"] == []
    assert d.store("no, not now", now=T0) is None


# ── mood ─────────────────────────────────────────────────────────

def test_mood_alone_does_not_trigger_a_recall():
    d = PCMDB(None)
    mid = d.store("I am happy with the garden", now=T0)
    joy = {"emotion": "joy"}
    for query in ("xylophone", "how are you?"):
        r = d.recall(query, now=T0 + 60, context=joy)
        assert r["hits"] == [] and r["null_probability"] == 1.0
        assert d.context_text(query, now=T0 + 60, context=joy) == ""
    assert top(d.recall("", now=T0 + 60, context=joy))["id"] == mid


def test_mood_leaves_the_null_probability_alone(db):
    plain = db.recall("Alice", now=T0 + DAY, limit=10, reinforce=False)
    moody = db.recall("Alice", now=T0 + DAY, limit=10, reinforce=False, context={"emotion": "joy"})
    assert moody["null_probability"] == plain["null_probability"]
    total = sum(h["probability"] for h in moody["hits"] if h["via"] != "link")
    assert total + moody["null_probability"] == pytest.approx(1.0, abs=1e-3)


# ── forgetting everything about something ────────────────────────

def test_forget_cue_finds_words_beyond_the_cue_limit():
    d = PCMDB(None, extractor=CueExtractor(max_cues=8))
    mid = d.store(LONG.format("zebra"), now=T0)
    assert "zebra" not in d.get(mid)["cues"]
    assert d.forget_cue("zebra") == 1
    assert d.get(mid) is None


def test_forget_cue_can_keep_memories_without_the_name():
    d = PCMDB(None)
    mid = d.store("Dinner with Alice in Rome", now=T0, meta={"who": "Alice", "n": 1})
    assert d.forget_cue("alice", drop_traces=False) == 1
    assert "alice" not in str(d.get(mid)).lower()
    assert "rome" in d.get(mid)["cues"] and d.get(mid)["meta"] == {"n": 1}


def test_forget_cue_ignores_stopwords_and_partial_words(db):
    assert db.forget_cue("the") == db.forget_cue("not") == db.forget_cue("ali") == 0
    assert db.stats()["traces"] == len(MEMORIES)


def files_mentioning(path, word):
    return [f.name for f in path.iterdir()
            if f.name != "pcmdb.lock" and word in f.read_bytes().lower()]


@pytest.mark.parametrize("by_id", [True, False])
def test_forgotten_memories_leave_the_files(tmp_path, by_id):
    with PCMDB(str(tmp_path)) as d:
        mid = d.store("Alice likes marzipan", now=T0)
        d.store("Bob plays chess", now=T0 + DAY)
        d._engine.compact()
        assert files_mentioning(tmp_path, b"alice likes marzipan") == ["pcmdb.2.snap", "pcmdb.2.snap.bak"]
        d.forget(mid) if by_id else d.forget_cue("alice")
        d.flush()
        assert files_mentioning(tmp_path, b"alice likes marzipan") == []
        assert d.stats()["traces"] == 1


def test_forgotten_memories_leave_the_files_by_themselves(tmp_path):
    with PCMDB(str(tmp_path)) as d:
        d.store("Alice likes marzipan", now=T0)
        assert files_mentioning(tmp_path, b"marzipan")
        d.forget_cue("marzipan")
        deadline = time.time() + 10
        while time.time() < deadline:
            try:
                if not files_mentioning(tmp_path, b"marzipan"):
                    break
            except FileNotFoundError:               # deleted while we looked
                pass
            time.sleep(0.02)
        assert files_mentioning(tmp_path, b"marzipan") == []


# ── damaged files, locking, odd input ────────────────────────────

@pytest.mark.parametrize("damage", [lambda b: b[: len(b) // 2], lambda b: b"not a database" * 900,
                                    lambda b: b[:100] + b"\x07" * (len(b) - 100)])
def test_damaged_store_is_kept_and_its_copy_used(tmp_path, damage, caplog):
    with PCMDB(str(tmp_path)) as d:
        d.store("Alice likes pizza", now=T0)
        d._engine.compact()
    main = tmp_path / "pcmdb.2.snap"
    bad = damage(main.read_bytes())
    main.write_bytes(bad)
    with PCMDB(str(tmp_path)) as d:
        assert "damaged" in caplog.text
        assert d.get(d.ids()[0])["raw"] == "Alice likes pizza"
        d.store("Bob plays chess", now=T0 + DAY)
    assert [f.read_bytes() for f in tmp_path.glob("*.corrupt-*")] == [bad]
    with PCMDB(str(tmp_path)) as d:
        assert d.stats()["traces"] == 2


def test_damaged_store_without_a_copy_is_not_overwritten(tmp_path):
    (tmp_path / "pcmdb.1.log").write_text("{broken" * 200)
    with PCMDB(str(tmp_path)) as d:
        d.store("Bob plays chess", now=T0)
    assert [f.read_text() for f in tmp_path.glob("*.corrupt-*")] == ["{broken" * 200]
    with PCMDB(str(tmp_path)) as d:
        assert d.stats()["traces"] == 1


def test_unreadable_store_raises_instead_of_starting_empty(tmp_path):
    with PCMDB(str(tmp_path)) as d:
        d.store("Alice likes pizza", now=T0)
    log = tmp_path / "pcmdb.1.log"
    good = log.read_bytes()
    log.write_bytes(good[:8] + b"\x63" + good[9:])       # a format of the future
    for _ in range(2):                                  # the second time: the lock was released
        with pytest.raises(OSError, match="version 99"):
            PCMDB(str(tmp_path))
    log.write_bytes(good)
    with PCMDB(str(tmp_path)) as d:
        assert d.stats()["traces"] == 1


def test_only_one_writer_per_store(tmp_path):
    d = PCMDB(str(tmp_path))
    d.store("Alice likes pizza", now=T0)
    d.flush()
    with pytest.raises(PCMDBLocked):
        PCMDB(str(tmp_path))
    reader = PCMDB(str(tmp_path), read_only=True)
    assert top(reader.recall("pizza", now=T0 + 60))["gist"] == "Alice likes pizza"
    for write in (lambda: reader.store("x marks spot"), lambda: reader.forget_cue("alice"),
                  lambda: reader.associate("a1", "b1"), reader.consolidate):
        with pytest.raises(PCMDBReadOnly):
            write()
    d.close()
    with pytest.raises(PCMDBReadOnly):
        d.store("Bob plays chess")
    PCMDB(str(tmp_path)).close()


def test_lock_holds_across_processes(tmp_path):
    import pathlib
    import subprocess
    import sys

    root = pathlib.Path(__file__).resolve().parents[2]
    with PCMDB(str(tmp_path)) as d:
        d.store("Alice likes pizza")
        d.flush()

        def cli(query):
            return subprocess.run([sys.executable, "-m", "pcmdb", "--path", str(tmp_path), query],
                                  cwd=root, capture_output=True, text=True, timeout=60)
        read, write = cli("RECALL pizza"), cli("STORE Bob plays chess")
        assert read.returncode == 0 and "Alice" in read.stdout and "read-only" in read.stderr
        assert write.returncode != 0 and "read-only" in write.stderr


def test_metadata_json_cannot_hold_does_not_break_saving(tmp_path):
    with PCMDB(str(tmp_path)) as d:
        mid = d.store("Alice likes pizza", now=T0, meta={"tags": {"a"}, 3: tmp_path})
    with PCMDB(str(tmp_path)) as d:
        assert d.get(mid)["meta"] == {"tags": ["a"], "3": str(tmp_path)}


def test_broken_characters_do_not_block_saving(tmp_path):
    with PCMDB(str(tmp_path)) as d:
        a = d.store("party \ud83d\ude00 with Alice \ud800", now=T0, kind="\ud800",
                    meta={"\ud800": "\ud800"}, cues=["tag\ud800"])
        d.store("Bob plays chess", now=T0 + DAY)
        assert "\U0001f600" in d.get(a)["raw"]        # split halves are joined
        d.recall("\ud800 chess", now=T0 + DAY)
    with PCMDB(str(tmp_path)) as d:
        assert d.stats()["traces"] == 2


def test_nan_importance_is_treated_as_average():
    d = PCMDB(None)
    assert d.get(d.store("Alice likes pizza", now=T0, importance=float("nan")))["importance"] == 0.5


# ── other languages ──────────────────────────────────────────────

@pytest.mark.parametrize("text, query, other", [
    ("प्रिया मुंबई में रहती है", "मुंबई", "राम दिल्ली जाता"),
    ("爱丽丝住在巴黎", "巴黎", "鲍勃喜欢下棋"),
    ("أليس تعيش في باريس", "باريس", "بوب يلعب الشطرنج"),
    ("Алиса живёт в Париже", "Париже", "Боб играет шахматы"),
    ("José visitó Málaga con Zoë", "Málaga", "Bob juega ajedrez"),
    ("Müller wohnt in Köln", "Köln", "Anna spielt Schach"),
    ("ฉันอยู่กรุงเทพ", "กรุงเทพ", "แมวกินปลา"),
])
def test_every_script_is_stored_recalled_and_forgotten(text, query, other):
    d = PCMDB(None)
    mid = d.store(text, now=T0)
    d.store(other, now=T0 + DAY)
    assert top(d.recall(query, now=T0 + 2 * DAY))["id"] == mid
    assert d.forget_cue(query) == 1 and d.get(mid) is None


@pytest.mark.parametrize("a, b", [("我对花生过敏", "我对花生不过敏"), ("Я ем мясо", "Я не ем мясо"),
                                  ("मैं मांस खाता हूँ", "मैं मांस नहीं खाता हूँ"),
                                  ("Ich esse Fleisch", "Ich esse kein Fleisch")])
def test_negation_in_other_languages_is_not_merged(a, b):
    d = PCMDB(None)
    assert d.store(a, now=T0) != d.store(b, now=T0 + 5)
    assert d.consolidate(now=T0 + DAY)["merged"] == 0


# ── ranking ──────────────────────────────────────────────────────

def reference(d):
    """The same memories in CueGraph, the readable version of PCGM."""
    g = CueGraph(d.embedder, d.params)
    for label, kind, _, created, seen in d._engine.cues():
        g.cues[label] = Cue(label, CUE_KINDS[kind], 0, created, seen)
        g.vectors[label] = d.embedder.encode(label)
    for tid in d.ids():
        t = d.get(tid)
        vec = d._engine.text_vector(tid)
        g.traces[tid] = Trace(**t, vec=None if vec is None else np.array(vec, np.float32))
    for a, b, w in d._engine.associations():
        g.assoc.setdefault(a, {})[b] = w
        g.assoc.setdefault(b, {})[a] = w
    g.rebuild_stats()
    return g


def close_to(pairs):
    return pytest.approx(dict(pairs), abs=1e-5)


def compare_with_reference(d, g, query, now, limit, mood=None):
    context = {"emotion": mood} if mood else None
    q, ctx = d._query_cues(query, context)
    vec = d._text_vector(query)
    vec = None if vec is None else np.frombuffer(vec, "<f4")
    want = g.recall(q, now, limit=limit, context=ctx, vector=vec)
    got = d.recall(query, now=now, limit=limit, context=context, reinforce=False, as_dict=False)
    assert got.null_probability == pytest.approx(want.null_probability, abs=1e-6)
    assert [h.score for h in got.hits] == pytest.approx([h.score for h in want.hits], abs=1e-5)
    assert {h.id: h.probability for h in got.hits} == close_to((h.id, h.probability) for h in want.hits)
    assert {h.id: (h.via, h.raw, h.gist, h.kind) for h in got.hits} == {
        h.id: (h.via, h.raw, h.gist, h.kind) for h in want.hits}
    for a, b in zip(got.hits, want.hits):
        if a.id == b.id:
            assert dict(a.matched) == close_to(b.matched)
    assert [a for _, a in got.activated] == pytest.approx([a for _, a in want.activated], abs=1e-5)
    completed = d._engine.recall(*d._query(query, context), now, limit, True, True, None, 0.15, None)[4]
    wanted = {c: p for c, _, p, _ in g.complete(want)}
    assert {c: p for c, _, p, _ in completed if p > 0.151} == close_to(
        (c, p) for c, p in wanted.items() if p > 0.151)
    ahead, wanted = d.predict(query, now=now, limit=3, context=context), g.predict(q, now, 3, ctx, vec)
    assert [h["probability"] for h in ahead["memories"]] == pytest.approx(
        [h.probability for h in wanted["memories"]], abs=1e-3)
    return len(want.hits)


@pytest.mark.parametrize("seed", range(6))
def test_engine_equals_the_readable_version_of_pcgm(seed):
    rng = random.Random(seed)
    d = PCMDB(None, max_traces=150, embedder=MeaningEmbedder() if seed == 5 else None)
    now = random_life(d, rng, WORDS + ["not", "happy", "sad"], 400)
    d._engine.check()
    g, found = reference(d), 0
    for _ in range(60):
        words = rng.sample(WORDS, rng.randint(1, 4))
        if rng.random() < 0.4:                          # a typo
            words[0] = words[0][:-2] + words[0][-1] + words[0][-2]
        if rng.random() < 0.2:
            words.append("not")
        found += compare_with_reference(d, g, " ".join(words), now + 3600, rng.choice([1, 5, 400]),
                                        rng.choice([None, "joy", "sadness"])) > 0
        assert all(d.strength(t, now) == pytest.approx(g.strength(g.traces[t], now), abs=1e-9)
                   for t in rng.sample(d.ids(), 5))
    assert found > 40


def formula(d, words, now):
    """DESIGN.md's score, one memory at a time."""
    p, traces = d.params, {i: d.get(i) for i in d.ids()}
    n = len(traces)
    df = {c: sum(c in t["cues"] for t in traces.values()) for c in words}
    mean = sum(len(t["cues"]) for t in traces.values()) / n
    own = {}
    for tid, t in traces.items():
        tf = (p.saturation + 1) / (1 + p.saturation * (1 - p.length_norm
                                                       + p.length_norm * len(t["cues"]) / mean))
        own[tid] = tf * sum(math.log(1 + (n - df[c] + 0.5) / (df[c] + 0.5)) for c in words if c in t["cues"])
    out = {}
    for tid, t in traces.items():
        s = own[tid] + p.share_forward * own.get(t["prev"], 0) + p.share_back * own.get(t["next"], 0)
        if s > 0:
            hours = max(now - t["stated"], 60) / 3600
            out[tid] = (s + p.importance_weight * (t["importance"] - 0.5)
                        - p.recency_weight * math.log(hours))
    return out


def test_reply_is_found_through_the_message_before_it():
    d = PCMDB(None)
    d.store("Sam: Which instrument did your grandmother teach you?", now=T0)
    reply = d.store("Kim: Oh, the cello! Every Sunday.", now=T0 + 30)
    d.store("Sam: Lovely weather outside", now=T0 + 9 * DAY)
    hits = d.recall("instrument grandmother", now=T0 + 10 * DAY)["hits"]
    assert hits[1]["id"] == reply and hits[1]["via"] == "temporal"


def test_latest_statement_wins_even_if_the_old_one_was_recalled_often():
    d = PCMDB(None)
    d.store("Alice lives in Paris", now=T0)
    for i in range(6):
        d.recall("Alice Paris", now=T0 + i * DAY)
    new = d.store("Alice lives in Rome", now=T0 + 10 * DAY)
    assert top(d.recall("where does Alice live", now=T0 + 11 * DAY))["id"] == new


def test_confidence_does_not_drift_as_the_store_grows():
    rng = random.Random(1)
    d = PCMDB(None)
    mid = d.store("Priya repaired the lighthouse telescope", now=T0)
    words = [f"{a}{b}" for a in WORDS for b in ("a", "o", "i", "u", "e")]
    for i in range(3000):
        d.store(" ".join(rng.sample(words, 6)), now=T0 + i * 3600)
    now = T0 + 3001 * 3600
    known = d.recall("who repaired the lighthouse telescope", now=now)
    assert top(known)["id"] == mid and known["null_probability"] < 0.3
    vague = d.recall(f"please explain quantum router password settings {words[0]}", now=now)
    assert vague["null_probability"] > 0.5


def test_ordinary_memories_last_for_months():
    d = PCMDB(None)
    mid = d.store("User: my locker is behind the gym", now=T0)
    d.consolidate(now=T0 + 365 * DAY)
    assert d.get(mid) is not None
    d.consolidate(now=T0 + 3 * 365 * DAY)
    assert d.get(mid) is None


def test_filters_limit_recall():
    d = PCMDB(None)
    ids = [d.store(f"Alice likes {food}", now=T0 + i * DAY, kind=kind, meta={"user": user})
           for i, (food, kind, user) in enumerate([("pizza", "fact", "u1"), ("sushi", "fact", "u2"),
                                                   ("bread", "event", "u1")])]
    d.associate(ids[0], ids[1], weight=0.9)

    def found(**kw):
        return {h["id"] for h in d.recall("Alice", now=T0 + 5 * DAY, **kw)["hits"]}
    assert found() == set(ids)
    assert found(where={"user": "u1"}) == {ids[0], ids[2]}
    assert found(where={"user": ["u1", "u2"], "kind": "fact"}) == {ids[0], ids[1]}
    assert found(since=T0 + DAY / 2, until=T0 + 1.5 * DAY) == {ids[1]}
    assert found(where={"user": "u3"}) == set()


class MeaningEmbedder:
    """Stand-in for a sentence model: words of one topic share a direction."""
    backend = "sentence-test"
    topics = [{"cardiologist", "job", "work"}, {"car", "vehicle"}, {"dog", "pet"}]

    def encode(self, text):
        v = np.array([sum(w in t for w in text.lower().split()) for t in self.topics] + [0.1])
        return (v / np.linalg.norm(v)).astype(np.float32)


def test_semantic_embedder_finds_paraphrases(tmp_path):
    emb = MeaningEmbedder()
    with PCMDB(str(tmp_path), embedder=emb) as d:
        d.store("Bought a red car", now=T0)
        dog = d.store("Rex the dog barked", now=T0 + DAY)
    with PCMDB(str(tmp_path), embedder=emb) as d:
        hit = top(d.recall("any pet", now=T0 + 2 * DAY))
        assert hit["id"] == dog
    assert PCMDB(None, embedder=emb, raw_ttl=0)._text_vector("a dog") is None


def test_eviction_keeps_the_newest_and_the_important():
    d = PCMDB(None, max_traces=400, session_gap=0)
    vip = d.store("The user's passport is in the safe", now=T0, importance=0.95)
    for i in range(450):
        last = d.store(f"entry{i}q thing{i}z", now=T0 + (i + 1) * 3600)
    assert d.stats()["traces"] <= 400
    assert d.get(vip) and d.get(last)


def random_life(d, rng, words, steps, check=lambda now: None):
    """A random mix of every operation that changes the graph."""
    now = T0
    for step in range(steps):
        now += rng.choice([20, 900, 40000])
        ids = d.ids()
        op = rng.random()
        if op < 0.6 or len(ids) < 5:
            d.store(" ".join(rng.sample(words, rng.randint(2, 7))), now=now, importance=rng.random())
        elif op < 0.8:
            d.recall(" ".join(rng.sample(words, 2)), now=now)
        elif op < 0.88:
            d.associate(*rng.sample(ids, 2), weight=rng.random())
        elif op < 0.93:
            d.forget(rng.choice(ids))
        elif op < 0.96:
            d.forget_cue(rng.choice(words), drop_traces=rng.random() < 0.5)
        else:
            d.consolidate(now=now)
        check(now)
    return now


WORDS = [a + b for a in ("lamp", "river", "stone", "cloud", "pepper", "violin")
         for b in ("wort", "field", "mark", "horn", "bank")]


@pytest.mark.parametrize("seed", range(4))
def test_scores_equal_the_formula_after_any_edits(seed):
    rng = random.Random(seed)
    d = PCMDB(None, max_traces=60)

    def check(now):
        d._engine.check()
        known = [w for w in rng.sample(WORDS, 3) if d._engine.holders([w])]
        if known:
            found = d._engine.recall([(w, 1.0) for w in known], [], [], None, now, 1000, False, False, None, None, None)[2]
            assert {h["id"]: h["score"] for h in found} == pytest.approx(formula(d, known, now), abs=1e-9)
    random_life(d, rng, WORDS, 250, check)


# ── saving ───────────────────────────────────────────────────

def contents(d):
    d._engine.check()
    return ([d.get(i) for i in d.ids()], sorted(d._engine.cues()), sorted(d._engine.associations()))


@pytest.mark.parametrize("seed", range(6))
def test_reloading_gives_back_exactly_what_was_in_memory(tmp_path, seed):
    rng = random.Random(seed)
    embedder = MeaningEmbedder() if seed == 5 else None
    with PCMDB(str(tmp_path), max_traces=40, embedder=embedder) as d:
        random_life(d, rng, WORDS, 150)
        if seed % 2:
            d._engine.compact()
        for i in range(3):
            d.store(f"{WORDS[i]} {WORDS[i + 9]} brandnew{i}", now=T0 + 9e7 + i)
        before = contents(d)
    with PCMDB(str(tmp_path), embedder=embedder) as d:
        assert contents(d) == before
        g = reference(d)                                # the vectors came back too
        compare_with_reference(d, g, f"{WORDS[0][:-2]}xx {WORDS[9]} dog", T0 + 1e8, 5)


def test_changing_the_embedder_embeds_everything_again(tmp_path):
    with PCMDB(str(tmp_path)) as d:
        dog = d.store("Rex the dog barked", now=T0)
        d.store("Bought a red car", now=T0 + DAY)
    for _ in range(2):
        with PCMDB(str(tmp_path), embedder=MeaningEmbedder()) as d:
            assert top(d.recall("any pet", now=T0 + 2 * DAY))["id"] == dog
    with PCMDB(str(tmp_path)) as d:
        assert top(d.recall("barkd rexx", now=T0 + 2 * DAY))["id"] == dog


def on_disk(path):
    with PCMDB(str(path), read_only=True) as d:
        return d.stats()["traces"]


def test_a_change_is_saved_soon_without_another_one_following(tmp_path):
    d = PCMDB(str(tmp_path), autosave_seconds=0.2)
    d.store("Alice likes pizza", now=T0)
    d.store("Bob plays chess", now=T0 + DAY)
    deadline = time.time() + 10
    while on_disk(tmp_path) < 2 and time.time() < deadline:
        time.sleep(0.05)
    assert on_disk(tmp_path) == 2
    d.close()


def test_relations_and_filters_survive_a_reload(tmp_path):
    with PCMDB(str(tmp_path)) as d:
        a = d.store("Alice likes pizza", now=T0, meta={"user": 1, "tags": ["x"]})
        b = d.store("Alice likes sushi", now=T0 + DAY, meta={"user": None})
        d.associate(a, b, 0.6, relation="same person")
    with PCMDB(str(tmp_path)) as d:
        assert d.get(a)["meta"] == {"user": 1, "tags": ["x"], "relations": {b: "same person"}}
        assert d.get(a)["links"] == {b: 0.6}

        def found(where):
            return {h["id"] for h in d.recall("Alice", now=T0 + 2 * DAY, where=where)["hits"]}
        assert found({"user": 1.0}) == found({"tags": [["x"]]}) == {a}
        assert found({"user": "1"}) == set()
        assert found({"user": None}) == {b} and found({"missing": None}) == {a, b}


def test_killed_while_writing_loses_nothing_acknowledged(tmp_path):
    import pathlib
    import subprocess
    import sys

    code = ("import sys; from pcmdb import PCMDB\n"
            "d = PCMDB(sys.argv[1], autosave_seconds=0)\n"
            "for i in range(100000): print(d.store(f'entry{i}q thing{i}z'), flush=True)")
    for _ in range(3):
        p = subprocess.Popen([sys.executable, "-c", code, str(tmp_path)], stdout=subprocess.PIPE,
                             text=True, cwd=pathlib.Path(__file__).resolve().parents[2])
        acknowledged = [p.stdout.readline().strip() for _ in range(40)]
        p.kill()
        p.communicate()
        with PCMDB(str(tmp_path)) as d:
            assert all(d.get(i) for i in acknowledged)


def test_recalls_and_saves_from_many_threads(tmp_path):
    import threading

    d = PCMDB(str(tmp_path), autosave_seconds=0.01)
    errors = []

    def work(seed):
        rng = random.Random(seed)
        try:
            for i in range(60):
                d.store(" ".join(rng.sample(WORDS, 5)), now=T0 + seed * DAY + i * 3600)
                d.recall(rng.choice(WORDS), now=T0 + 90 * DAY)
                if i % 20 == 19:
                    d.consolidate(now=T0 + 90 * DAY)
                    d.forget_cue(rng.choice(WORDS))
        except Exception as e:
            errors.append(e)
    threads = [threading.Thread(target=work, args=(s,)) for s in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
        assert not t.is_alive()                     # no deadlock
    before = contents(d)
    d.close()
    assert errors == []
    with PCMDB(str(tmp_path)) as d:
        assert contents(d) == before


# ── HTTP server ──────────────────────────────────────────────────

@pytest.fixture
def server(tmp_path):
    import http.client
    import json
    import threading

    from pcmdb.server import Keys, PCMDBServer

    keys = {u: Keys(str(tmp_path)).add(u) for u in ("ann", "ben", "cat")}
    srv = PCMDBServer(str(tmp_path), port=0, max_open=2, autosave_seconds=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def call(user, operation, raw=None, method="POST", **body):
        con = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=20)
        headers = {"Authorization": f"Bearer {keys.get(user, 'wrong')}"}
        con.request(method, f"/v1/{operation}", raw if raw is not None else json.dumps(body), headers)
        reply = con.getresponse()
        data = json.loads(reply.read())
        con.close()
        return reply.status, data.get("result", data)
    call.root = tmp_path
    yield call
    srv.shutdown()
    srv.server_close()


def test_server_keeps_users_apart(server):
    status, mid = server("ann", "store", text="My locker code is 4417", kind="fact")
    assert status == 200 and mid
    assert server("ann", "recall", query="locker code")[1]["hits"][0]["id"] == mid
    assert server("ben", "recall", query="locker code")[1]["hits"] == []
    assert server("ben", "get", trace_id=mid)[1] is None
    assert server("ben", "forget", trace_id=mid)[1] is False
    server("ben", "store", text="Ben likes tea")
    server("cat", "store", text="Cat likes milk")           # third user: the first store closes
    assert server("ann", "stats")[1]["traces"] == 1         # and opens again


def test_server_rejects_bad_requests(server):
    assert server("nobody", "stats")[0] == 401
    assert server("ann", "health", method="GET")[0] == 200
    assert server("ann", "close")[0] == server("ann", "../ben/stats")[0] == 404
    for operation, raw in [("store", "{"), ("store", "[]"), ("store", "{}"), ("store", "[" * 5000),
                           ("store", '{"text": 5}'), ("store", '{"text": "a", "keep_raw": true}'),
                           ("recall", '{"query": "a", "limit": 100000}'),
                           ("recall", '{"query": "a", "as_dict": false}')]:
        assert server("ann", operation, raw=raw)[0] == 400, raw
    assert server("ann", "store", raw="x" * 1_000_001)[0] in (413,)


def test_server_stores_keys_only_as_hashes(server):
    from pcmdb.server import Keys

    keys = Keys(str(server.root))
    key = keys.add("dan")
    assert key not in (server.root / "keys.json").read_text()
    assert Keys(str(server.root)).user(key) == "dan" and keys.user("x") is None
    for bad in ("", "../ann", "a/b", "A", "a" * 65):
        with pytest.raises(ValueError):
            keys.add(bad)


def test_server_handles_many_clients(server):
    from concurrent.futures import ThreadPoolExecutor

    def one(i):
        return server(("ann", "ben", "cat")[i % 3], "store", text=f"entry{i}q thing{i}z")[0]
    with ThreadPoolExecutor(12) as pool:
        assert set(pool.map(one, range(90))) == {200}
    assert [server(u, "stats")[1]["traces"] for u in ("ann", "ben", "cat")] == [30, 30, 30]


# ── agent integration ────────────────────────────────────────────

def test_memory_system_feeds_pcmdb(tmp_path, monkeypatch):
    monkeypatch.setenv("PCMDB_ENABLED", "1")
    from memory import MemorySystem

    mem = MemorySystem(str(tmp_path))
    assert mem.pcmdb is not None
    mem.learn_fact("The user's sister Priya is a doctor in Mumbai")
    mem.log_episode("open notepad and write a shopping list", "done", 4, True)
    mem.add_knowledge("Priya", "lives in", "Mumbai")
    mem.remember("User: I love hiking in the Alps\nMe: That sounds amazing!", kind="conversation")
    ctx = mem.recall_context("Where does Priya work?")
    assert "Priya" in ctx
    assert "Alps" in mem.recall_context("hiking trip")
    assert mem.consolidate_associative()["traces_after"] >= 3


def test_memory_system_without_pcmdb(tmp_path, monkeypatch):
    monkeypatch.setenv("PCMDB_ENABLED", "0")
    from memory import MemorySystem

    mem = MemorySystem(str(tmp_path))
    assert mem.pcmdb is None
    mem.learn_fact("anything")
    assert mem.recall_context("anything") == ""
    assert mem.remember("x y z") is None
