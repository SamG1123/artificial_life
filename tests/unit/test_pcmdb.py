import time

import pytest

from pcmdb import PCMDB, MQLError, PCMDBLocked, PCMDBReadOnly, mql
from pcmdb.extract import CueExtractor, stem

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
    total = sum(h["probability"] for h in r["hits"] if h["via"] == "cue") + r["null_probability"]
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
    assert all("luigi" in h["cues"] for h in result["hits"] if h["via"] == "cue")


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
    assert d.get(next(iter(d.graph.traces)))["cues"]["not"] > 0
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
    total = sum(h["probability"] for h in moody["hits"] if h["via"] == "cue")
    assert total + moody["null_probability"] == pytest.approx(1.0, abs=1e-3)


# ── forgetting everything about something ────────────────────────

def test_forget_cue_finds_words_beyond_the_cue_limit():
    d = PCMDB(None)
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


def test_forgotten_memories_leave_the_files(tmp_path):
    with PCMDB(str(tmp_path)) as d:
        d.store("Alice likes pizza", now=T0)
    with PCMDB(str(tmp_path)) as d:                 # this start writes the backup
        assert (tmp_path / "pcmdb.json.bak").exists()
        d.forget_cue("alice")
        for f in tmp_path.glob("pcmdb.json*"):
            assert "alice" not in f.read_text(encoding="utf-8").lower()


# ── damaged files, locking, odd metadata ─────────────────────────

@pytest.mark.parametrize("damage", [lambda b: b[: len(b) // 2], lambda b: b"[]", lambda b: b"\xff\xfe"])
def test_damaged_store_is_kept_and_backup_restored(tmp_path, damage):
    with PCMDB(str(tmp_path)) as d:
        d.store("Alice likes pizza", now=T0)
    PCMDB(str(tmp_path)).close()                    # a good start makes the backup
    main = tmp_path / "pcmdb.json"
    bad = damage(main.read_bytes())
    main.write_bytes(bad)
    with PCMDB(str(tmp_path)) as d:
        assert d.stats()["traces"] == 1
        d.store("Bob plays chess", now=T0 + DAY)
    assert [f.read_bytes() for f in tmp_path.glob("*.corrupt-*")] == [bad]
    with PCMDB(str(tmp_path)) as d:
        assert d.stats()["traces"] == 2


def test_damaged_store_without_backup_is_not_overwritten(tmp_path):
    (tmp_path / "pcmdb.json").write_text("{broken")
    with PCMDB(str(tmp_path)) as d:
        d.store("Bob plays chess", now=T0)
    assert [f.read_text() for f in tmp_path.glob("*.corrupt-*")] == ["{broken"]


def test_unreadable_store_raises_instead_of_starting_empty(tmp_path, monkeypatch):
    with PCMDB(str(tmp_path)) as d:
        d.store("Alice likes pizza", now=T0)

    def deny(path):
        raise PermissionError(path)
    with monkeypatch.context() as m:
        m.setattr("pcmdb.db._read_doc", deny)
        with pytest.raises(PermissionError):
            PCMDB(str(tmp_path))
    with PCMDB(str(tmp_path)) as d:                 # and the lock was released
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
