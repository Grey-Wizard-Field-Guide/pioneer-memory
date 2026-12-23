"""Narration writes: a finished beat or tile is one ready instance in the Hot Buffer.

Offline. A LOCAL folder holds the tools' store (`raw`, and the run row, setup records and failure log the
pass writes as today) and, beside it, a Hot Buffer of the store crate's layout with `flush_log` and the
new-shape home tables the live reads open (all empty here). A stub model answers the narrator and the
summarizer; a stub embedder answers `[embedder]`. Nothing is called, nothing leaves the machine.

    cd inputs/tools && uv run --offline --no-project --with lancedb==0.37.1 --with pylance==10.0.0 \\
        --with pyarrow==25.0.1 --with tiktoken==0.13.0 --with pytest==9.1.1 \\
        python -m pytest test_narrate_writes.py -q
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re

import lance
import lancedb
import pyarrow as pa
import pytest

import dofm
import hot_buffer as hb
import narrate
import store
from schema import Raw

W = 4                                     # small vector width for offline tests (2048 in live stores)
REAL_EMBED = narrate.Llm.embed
SESSION = "sess-a"


# ---- the buffer and the new-shape home tables, as the live reads open them -------------------------

def _s(n, null=True):
    return pa.field(n, pa.string(), null)


def _vec(width):
    return pa.list_(pa.field("item", pa.float32(), True), width)


def buffer_schema(width: int = W) -> pa.Schema:
    """`hot_buffer` in the store crate's layout (as `test_hot_buffer.py` builds it), `width` wide."""
    f64 = lambda n: pa.field(n, pa.float64(), True)
    i64 = lambda n: pa.field(n, pa.int64(), True)
    beat = pa.struct([_s("id"), _s("session"), _s("fingerprint"), i64("seq"), _s("text"), _s("ts"),
                      i64("first_seq"), i64("last_seq"), _s("run_id")])
    tile = pa.struct([_s("id"), _s("session"), _s("narration_fp"), _s("rollup_fp"), i64("rank"), i64("seq"),
                      i64("lo"), i64("hi"), _s("text"), pa.field("children", pa.list_(pa.field("item", pa.string(), True)), True),
                      _s("ts"), _s("run_id")])
    edge = pa.struct([_s("id"), _s("src"), _s("dst"), _s("relation"), f64("valence"), f64("hot"), f64("central"),
                      _s("ts"), _s("source_session")])
    fields = [_s("instance_id", False), _s("node_id", False), _s("status", False),
              pa.field("ready", pa.bool_(), False), pa.field("deleted", pa.bool_(), False), _s("reason")]
    fields += [_s(c) for c in ("category", "modality", "text", "title", "asset_ref", "project", "ts_first", "ts_last",
                                "meta", "run_id", "read_by", "block_id", "default_embedding")]
    fields += [f64(c) for c in ("x", "y", "x3", "y3", "z3")]
    fields += [_s("object_kind"), pa.field("embedder", _vec(width), True),
               _s("embedder_setup"), _s("embedder_status"), pa.field("beat", beat, True), pa.field("tile", tile, True),
               pa.field("edges", pa.list_(pa.field("item", edge, True)), False),
               _s("task_type", False), _s("setup"), _s("writer", False), _s("written_at", False)]
    return pa.schema(fields)


HOME = ("nodes", "node_embedding", "edges", "session_cache", "narrative_summary")


def make_buffer(base: str, width: int = W) -> str:
    """A Hot Buffer, `flush_log`, and the five home block tables (empty, new shape) under `base`."""
    lance.write_dataset(buffer_schema(width).empty_table(), f"{base}/hot_buffer")
    log = pa.schema([_s(c, False) for c in ("flush_id", "started", "finished", "version", "landed")]
                    + [pa.field("checked_in", pa.int64(), False)] + [_s(c, False) for c in ("missed", "left")])
    lance.write_dataset(log.empty_table(), f"{base}/flush_log")
    nodes = pa.schema([_s("id", False)] + [_s(c) for c in ("category", "modality", "text", "title", "asset_ref",
                                                            "project", "ts_first", "ts_last", "meta", "run_id",
                                                            "read_by", "block_id", "default_embedding")]
                      + [pa.field(c, pa.float64(), True) for c in ("x", "y", "x3", "y3", "z3")])
    emb = pa.schema([_s("node_id", False), _s("category", False), _s("object_kind"), _s("modality", False),
                     pa.field("embedder", _vec(width), True), _s("embedder_setup"), _s("embedder_status"),
                     _s("ts", False)])
    edges = pa.schema([_s("id", False), _s("src", False), _s("dst", False), _s("relation", False)]
                      + [pa.field(c, pa.float64(), False) for c in ("valence", "hot", "central")]
                      + [_s("ts", False), _s("source_session", False)])
    i64 = lambda n: pa.field(n, pa.int64(), False)
    beats = pa.schema([_s("id", False), _s("session", False), _s("fingerprint", False), i64("seq"), _s("text", False),
                       _s("ts", False), i64("first_seq"), i64("last_seq"), _s("run_id"), _s("status", False)])
    tiles = pa.schema([_s("id", False), _s("session", False), _s("run_id", False), _s("narration_fp", False),
                       _s("rollup_fp", False), i64("rank"), i64("seq"), i64("lo"), i64("hi"), _s("text", False),
                       pa.field("children", pa.list_(pa.field("item", pa.string(), True)), False), _s("ts", False),
                       _s("status", False)])
    for name, schema in zip(HOME, (nodes, emb, edges, beats, tiles)):
        lance.write_dataset(schema.empty_table(), f"{base}/{name}")
    return base


def home_versions(base: str) -> dict[str, int]:
    return {n: lance.dataset(f"{base}/{n}").version for n in HOME}


def buffer_rows(base: str) -> list[dict]:
    return sorted(lance.dataset(f"{base}/hot_buffer").to_table().to_pylist(), key=lambda r: r["instance_id"])


# ---- the stub model and the stub embedder ------------------------------------------------------------

def vec_of(text: str, width: int = W) -> list[float]:
    """A deterministic vector for a text: what the stub embedder answers."""
    h = hashlib.sha256(text.encode()).digest()
    return [float(b) / 255.0 + 0.01 for b in h[:width]]


def write_roles(folder, width: int = W) -> pathlib.Path:
    """A task-type file with the narrator, the summarizer and the embedder, at a model and an endpoint
    nothing calls (the stubs answer). The tools find it by DT_LLM_ROLES."""
    folder = pathlib.Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "narrator.md").write_text("Narrate the exchange in the past tense.")
    (folder / "summarizer.md").write_text("Summarize the blocks below.")
    path = folder / "llm-roles.toml"
    path.write_text(
        '[narrator]\nmodel = "stub-model"\nendpoint = "http://127.0.0.1:9/none"\nprompt = "narrator.md"\n'
        'mode = "lowthink"\ntemperature = 0.0\nview = "signal"\n\n'
        '[summarizer]\nmodel = "stub-model"\nendpoint = "http://127.0.0.1:9/none"\nprompt = "summarizer.md"\n'
        'mode = "lowthink"\ntemperature = 0.2\n\n'
        f'[embedder]\nkind = "embedding"\nmodel = "stub-embedder"\nendpoint = "http://127.0.0.1:9/none"\n'
        f'width = {width}\nnormalize = false\n')
    return path


class Stubs:
    """The stub model (`call`) and the stub embedder (`embed`), with what each was asked."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []        # (system, user)
        self.embedded: list[list[str]] = []           # one list of texts per embedder call
        self.fail_step: int | None = None            # the narrator raises for this exchange
        self.empty_step: int | None = None           # the narrator answers nothing for this exchange
        self.leak_on: str | None = None              # the summarizer drafts (leaks) when its content holds this
        self.embed_fail: str | None = None           # the embedder raises for this text

    def call(self, user: str, system: str, cfg: dict) -> str:
        self.calls.append((system, user))
        if system == dofm._VERIFY_SYSTEM:
            return "DRAFTING"
        if "THIS EXCHANGE:" in user:
            step = int(re.search(r"please do step (\d+)", user.split("THIS EXCHANGE:", 1)[1]).group(1))
            if step == self.fail_step:
                raise RuntimeError("endpoint down")
            if step == self.empty_step:
                return ""
            return f"Narrated step {step}."
        content = user.split("SUMMARIZE THIS:", 1)[1]
        if self.leak_on and self.leak_on in content:
            return "Need ensure 2-3 sentences.\nMaybe shorter. Final."
        return "Summary " + hashlib.sha256(content.encode()).hexdigest()[:12] + "."

    def embed(self, llm, texts: list[str]) -> list[list[float]]:
        self.embedded.append(list(texts))
        if self.embed_fail in texts:
            raise RuntimeError("embedder down")
        return [vec_of(t, llm.width) for t in texts]


def raw_rows(n: int, interrupt: int | None = None) -> list[dict]:
    """`n` exchanges; exchange `interrupt` (when given) is a bare interruption: a user turn, no answer."""
    rows, seq = [], 0
    for i in range(n):
        turns = ([("user", "message", "[Request interrupted by user]")] if i == interrupt else
                 [("user", "message", f"please do step {i}"), ("assistant", "response", f"did step {i}")])
        for role, kind, text in turns:
            rows.append({"id": f"raw:{SESSION}/{seq:06d}", "session": SESSION, "seq": seq, "role": role,
                         "text": text, "source": "claude-code", "title": "t", "kind": kind,
                         "ts": f"2026-09-29T00:{seq // 60:02d}:{seq % 60:02d}+00:00", "project": "p",
                         "created": "2026-09-29T00:00:00+00:00", "is_subagent": False})
            seq += 1
    return rows


@pytest.fixture
def world(tmp_path, monkeypatch):
    """The tools' local store, the buffer beside it, the task-type file, and the two stubs."""
    buf = make_buffer(str(tmp_path / "buffer"))
    monkeypatch.setattr(hb, "location", lambda: (buf, None))
    monkeypatch.setenv("DT_LLM_ROLES", str(write_roles(tmp_path / "roles")))
    monkeypatch.delenv("DT_MODEL_CALL_CAP", raising=False)
    stubs = Stubs()
    monkeypatch.setattr(narrate.Llm, "embed", lambda self, texts: stubs.embed(self, texts))
    db = lancedb.connect(str(tmp_path / "lance"))
    store.write_table(db, "raw", Raw, [])

    class World:
        pass

    w = World()
    w.db, w.buf, w.stubs = db, buf, stubs

    def run(n: int, interrupt: int | None = None, concurrency: int = 4, run_id: str | None = None,
            top: bool = False, clean: bool = False):
        store.upsert_rows(db, "raw", Raw, raw_rows(n, interrupt))
        return dofm.digest_forward(SESSION, run_id=run_id, call=stubs.call, db=db, concurrency=concurrency,
                                   complete_only=not top, clean=clean)

    w.run = run
    return w


def by_block(rows: list[dict]) -> dict[str, dict]:
    return {r["block_id"]: r for r in rows}


# ================================================================================================
# the pure half: ids, links, the instance
# ================================================================================================

def test_ids_are_by_task_type_and_position_and_hold_no_fingerprint():
    assert dofm.beat_id("s", 7) == "narration:s/000007"
    assert dofm.beat_id("s", 123456) == "narration:s/123456"
    assert dofm.block_node_id("narration:s/000007") == "object:narration:s/000007"
    assert dofm.block_node_id("tile:abc") == "object:tile:abc"


def _beat(seq, text="b", ts="t"):
    return hb.BeatRecord(dofm.beat_id("s", seq), "s", "nfp", seq, text, ts, 2 * seq, 2 * seq + 1, "run_x")


def _tile(rank, seq, children, text="t", ts="t"):
    return hb.TileRecord(f"tile:{rank}-{seq}", "s", "", "rfp", rank, seq, seq * rank, seq * rank + rank - 1, text,
                         children, ts, "run_x")


def test_the_links_of_a_beat_a_tile_and_the_first_block():
    v = {dofm.beat_id("s", 0): [1.0, 0.0], dofm.beat_id("s", 1): [1.0, 1.0], "tile:4-0": [0.0, 1.0]}
    first = dofm.immediate_edges(_beat(0), before=None, children=[], vectors=v, session="s", run_id="run_x")
    assert first == [], "the first beat has no block before it"
    [nxt] = dofm.immediate_edges(_beat(1, ts="t1"), before=dofm.beat_id("s", 0), children=[], vectors=v,
                                 session="s", run_id="run_x")
    assert (nxt.id, nxt.src, nxt.dst, nxt.relation) == (
        "object:narration:s/000000|next|object:narration:s/000001", "object:narration:s/000000",
        "object:narration:s/000001", "next")
    assert (nxt.valence, nxt.hot, nxt.ts, nxt.source_session) == (1.0, 1.0, "t1", "s|run_x/R0")
    assert nxt.central == pytest.approx(1 / 2 ** 0.5)
    kids = [dofm.beat_id("s", j) for j in range(4)]
    edges = dofm.immediate_edges(_tile(4, 1, kids, ts="t2"), before="tile:4-0", children=kids, vectors=v,
                                 session="s", run_id="run_x")
    assert [(e.relation, e.src, e.dst) for e in edges] == [("next", "object:tile:4-0", "object:tile:4-1")] + [
        ("parent_of", "object:tile:4-1", f"object:{k}") for k in kids]
    assert all(e.source_session == "s|run_x/R4" and e.ts == "t2" for e in edges)
    assert all(e.central == 0.0 for e in edges), "an end with no vector known (here, the tile itself): 0.0"
    twice = dofm.immediate_edges(_tile(4, 0, kids[:2] * 2), before=None, children=kids[:2] * 2, vectors=v,
                                 session="s", run_id="run_x")
    assert len(twice) == 2, "each child once"


def test_the_instance_is_whole_ready_and_the_buffer_takes_it():
    b = _beat(3, text="He read the file.", ts="2026-09-29T00:00:03+00:00")
    edges = dofm.immediate_edges(b, before=dofm.beat_id("s", 2), children=[], vectors={}, session="s", run_id="run_x")
    prov = hb.Provenance("narrator", "nfp", dofm.WRITER)
    i = dofm.block_instance(b, run_id="run_x", status=hb.PASSING, reason=None, vector=[0.1] * W,
                            embedder_setup="esetup", edges=edges, provenance=prov)
    n = i.node
    assert (n.id, n.category, n.modality, n.text, n.title) == ("object:narration:s/000003", "object", "text",
                                                               "He read the file.", "beat 3")
    assert (n.asset_ref, n.project, n.ts_first, n.ts_last, n.run_id, n.read_by, n.block_id, n.default_embedding) == (
        "", "s", b.ts, b.ts, "run_x", None, b.id, "embedder")
    assert (n.x, n.y, n.x3, n.y3, n.z3) == (0.0,) * 5
    assert json.loads(n.meta) == {"rank": 0, "seq": 3, "lo": 3, "hi": 3, "first_seq": 6, "last_seq": 7, "recipe": "nfp"}
    assert i.object_kind == "beat" and i.block is b and i.edges == edges and i.ready
    assert (i.status, i.reason) == ("passing", None)
    assert i.vectors["embedder"] == hb.Embedding([0.1] * W, "esetup", "current") and list(i.vectors) == ["embedder"]
    assert i.provenance == prov
    t = _tile(16, 2, ["tile:4-8"], text="A stretch.")
    ti = dofm.block_instance(t, run_id="run_x", status=hb.MISSED, reason="empty model answer", vector=None,
                             embedder_setup=None, edges=[], provenance=hb.Provenance("summarizer", "rfp", dofm.WRITER))
    assert ti.node.title == "r16 tile 2 (beats 32–47)" and ti.object_kind == "tile" and ti.vectors == {}
    assert json.loads(ti.node.meta) == {"rank": 16, "seq": 2, "lo": 32, "hi": 47, "recipe": "rfp"}
    hb.check_instances([i, ti], {"embedder": W})        # every refusal write_instances makes: none
    with pytest.raises(ValueError, match="has no reason"):
        dofm.block_instance(b, run_id="r", status=hb.MISSED, reason=None, vector=None, embedder_setup=None,
                            edges=[], provenance=prov)
    with pytest.raises(ValueError, match="carries a vector"):
        dofm.block_instance(b, run_id="r", status=hb.MISSED, reason="x", vector=[0.0] * W, embedder_setup=None,
                            edges=[], provenance=prov)
    # a passing block whose vector could not be made is not complete: written NOT ready (turn 2)
    incomplete = dofm.block_instance(b, run_id="r", status=hb.PASSING, reason=None, vector=None,
                                     embedder_setup=None, edges=[], provenance=prov)
    assert (incomplete.ready, incomplete.vectors, incomplete.status) == (False, {}, "passing")
    hb.check_instances([incomplete], {"embedder": W})


# ================================================================================================
# the pass: one ready instance per block, one write each, and no home block table written
# ================================================================================================

def test_a_pass_writes_one_ready_instance_per_block_in_one_write_each(world):
    before = lance.dataset(f"{world.buf}/hot_buffer").version
    home = home_versions(world.buf)
    dg = world.run(8)
    rows = buffer_rows(world.buf)
    blocks = dofm.pyramid_blocks(8)                        # 8 beats, 2 rank-4 tiles
    assert len(rows) == len(blocks) == 10
    assert lance.dataset(f"{world.buf}/hot_buffer").version == before + 10, "one write per block"
    assert dg.cost.writes == {"hot_buffer": 10, "digest_run": 1, "narrative_run": 3}, \
        "the blocks to the buffer; the run row and three setup records as today (rank 4 has no own setup here)"
    assert "home block tables written: none" in dg.cost.line()
    setup = narrate.llm("embedder").fingerprint
    nfp, r4 = narrate.llm("narrator").fingerprint, narrate.llm("summarizer", rank=4).fingerprint
    got = by_block(rows)
    for seq in range(8):
        r = got[dofm.beat_id(SESSION, seq)]
        assert (r["node_id"], r["object_kind"], r["status"], r["reason"], r["ready"], r["deleted"]) == (
            f"object:narration:{SESSION}/{seq:06d}", "beat", "passing", None, True, False)
        assert (r["category"], r["modality"], r["text"], r["title"], r["project"], r["run_id"]) == (
            "object", "text", f"Narrated step {seq}.", f"beat {seq}", SESSION, dg.run_id)
        assert r["embedder"] == pytest.approx(vec_of(f"Narrated step {seq}."))
        assert (r["embedder_setup"], r["embedder_status"], r["default_embedding"]) == (setup, "current", "embedder")
        assert r["beat"]["seq"] == seq and r["beat"]["fingerprint"] == nfp and r["beat"]["run_id"] == dg.run_id
        assert r["tile"] is None and r["ts_first"] == r["ts_last"] == r["beat"]["ts"] != ""
        assert (r["task_type"], r["setup"], r["writer"]) == ("narrator", nfp, "dofm.py digest-run")
        assert "run" not in json.loads(r["meta"])
    for k in range(2):
        r = got[dg._tile_id(4, k)]
        assert (r["object_kind"], r["status"], r["ready"], r["title"]) == (
            "tile", "passing", True, f"r4 tile {k} (beats {4 * k}–{4 * k + 3})")
        assert r["tile"]["children"] == [dofm.beat_id(SESSION, j) for j in range(4 * k, 4 * k + 4)]
        assert (r["task_type"], r["setup"]) == ("summarizer", r4) and r["tile"]["rollup_fp"] == r4
        assert r["embedder"] == pytest.approx(vec_of(r["text"]))
    # the pass wrote no home block table: the buffer's home tables have not moved, and the tools' own
    # store holds none of the five
    assert home_versions(world.buf) == home
    assert not set(HOME) & set(store.table_names(world.db))
    # the embedder's setup is recorded beside the narrator's and the summarizer's
    runs = {r["fingerprint"]: r["role"] for r in world.db.open_table("narrative_run").to_arrow().to_pylist()}
    assert runs[setup] == "embedder" and runs[nfp] == "narrator"


def test_the_links_a_pass_writes(world):
    world.run(8, concurrency=1)                            # one at a time: the block before is always done
    got = by_block(buffer_rows(world.buf))
    b = lambda j: dofm.beat_id(SESSION, j)
    assert got[b(0)]["edges"] == [], "the first beat carries no link"
    for j in range(1, 8):
        [e] = got[b(j)]["edges"]
        assert (e["relation"], e["src"], e["dst"]) == ("next", f"object:{b(j - 1)}", f"object:{b(j)}")
        assert e["id"] == f"object:{b(j - 1)}|next|object:{b(j)}"
        assert e["central"] == pytest.approx(dofm._cos(vec_of(f"Narrated step {j - 1}."), vec_of(f"Narrated step {j}.")))
        assert (e["valence"], e["hot"], e["ts"]) == (1.0, 1.0, got[b(j)]["beat"]["ts"])
    tiles = [r for r in got.values() if r["object_kind"] == "tile"]
    t0, t1 = sorted(tiles, key=lambda r: r["tile"]["seq"])
    assert [e["relation"] for e in t0["edges"]] == ["parent_of"] * 4, "the first tile: no next"
    assert [(e["relation"], e["src"]) for e in t1["edges"]][0] == ("next", t0["node_id"])
    assert [e["dst"] for e in t1["edges"][1:]] == [f"object:{b(j)}" for j in range(4, 8)]
    for e in t1["edges"][1:]:
        child = got[e["dst"][len("object:"):]]
        assert e["src"] == t1["node_id"] and e["central"] == pytest.approx(dofm._cos(t1["embedder"], child["embedder"]))
        assert e["source_session"].endswith("/R4") and e["ts"] == t1["tile"]["ts"]


# ---- the four missed cases ---------------------------------------------------------------------------

def test_an_interrupt_is_missed_with_its_reason_no_vector_and_no_call(world):
    world.run(8, interrupt=2)
    r = by_block(buffer_rows(world.buf))[dofm.beat_id(SESSION, 2)]
    assert (r["status"], r["reason"], r["embedder"], r["ready"]) == ("missed", "interrupted — nothing to narrate", None, True)
    assert r["text"] == "(interrupted — nothing to narrate)" and r["embedder_setup"] is None
    assert not [u for _, u in world.stubs.calls if "THIS EXCHANGE:" in u and "[Request interrupted" in u.split("THIS EXCHANGE:", 1)[1]]
    assert all(r["text"] not in texts for texts in world.stubs.embedded)


def test_an_empty_answer_is_missed_with_its_reason(world):
    world.stubs.empty_step = 5
    world.run(8)
    r = by_block(buffer_rows(world.buf))[dofm.beat_id(SESSION, 5)]
    assert (r["status"], r["reason"], r["embedder"], r["text"]) == ("missed", "empty model answer", None, "(no output)")


def test_a_failed_call_is_missed_with_its_reason_beside_todays_parse_error_row(world):
    world.stubs.fail_step = 6
    dg = world.run(8)
    r = by_block(buffer_rows(world.buf))[dofm.beat_id(SESSION, 6)]
    assert (r["status"], r["reason"], r["embedder"]) == ("missed", "model call failed: RuntimeError: endpoint down", None)
    assert r["text"] == dofm.GAP, "its row keeps today's text for that case"
    [err] = world.db.open_table("parse_error").search().where("kind = 'beat_failed'").to_list()
    assert (err["seq"], err["signal"], err["tile_id"], err["run_id"]) == (
        6, "RuntimeError: endpoint down", dofm.beat_id(SESSION, 6), dg.run_id)


def test_a_failed_calls_reason_is_the_first_800_characters():
    assert dofm.reason_failed(ValueError("x" * 2000)) == "model call failed: " + ("ValueError: " + "x" * 2000)[:800]


def test_a_leak_that_survives_its_rebuilds_is_missed_with_the_checks_signal(world):
    world.stubs.leak_on = "Narrated step 4."
    world.run(8)
    got = by_block(buffer_rows(world.buf))
    [t1] = [r for r in got.values() if r["object_kind"] == "tile" and r["tile"]["seq"] == 1]
    assert (t1["status"], t1["reason"], t1["embedder"]) == ("missed", "leak survived its rebuilds: planning voice x2", None)
    assert t1["text"] == "Need ensure 2-3 sentences.\nMaybe shorter. Final.", "its row keeps today's text"
    outcomes = [r["outcome"] for r in world.db.open_table("parse_error").search().where("kind = 'tile_leak'").to_list()]
    assert outcomes == ["kept_bad"] * 3, "the first answer and its two rebuilds, as today"
    [t0] = [r for r in got.values() if r["object_kind"] == "tile" and r["tile"]["seq"] == 0]
    assert t0["status"] == "passing" and t0["embedder"] is not None


# ---- the summarizer is told a missed child is missing ------------------------------------------------

def test_a_tile_above_a_missed_child_is_given_the_gap_text(world):
    world.run(8, interrupt=2)
    [content] = [u.split("SUMMARIZE THIS:", 1)[1] for s, u in world.stubs.calls
                 if "SUMMARIZE THIS:" in u and "Narrated step 1." in u.split("SUMMARIZE THIS:", 1)[1]]
    assert content.split("\n\nWrite the summary now")[0] == "\n" + "\n\n".join(
        ["Narrated step 0.", "Narrated step 1.", dofm.GAP, "Narrated step 3."])
    assert "(interrupted — nothing to narrate)" not in content
    t0 = [r for r in buffer_rows(world.buf) if r["object_kind"] == "tile" and r["tile"]["seq"] == 0][0]
    assert t0["status"] == "passing", "the tile above a missed beat still passes"


def test_the_gap_text_is_decided_by_the_status_in_content_and_background(world):
    """Tile (4,0) is missed with a drafting text that is NOT the gap text. The tile that takes it as a
    child, (16,0), and the one that takes it as background, (16,1), are given the gap text."""
    world.stubs.leak_on = "Narrated step 0."
    dg = world.run(32)
    drafting = "Need ensure 2-3 sentences.\nMaybe shorter. Final."
    assert dg.status[(4, 0)] == "missed" and dg.tiles[(4, 0)] == drafting
    tile_prompts = [u for s, u in world.stubs.calls if s != dofm._VERIFY_SYSTEM and "SUMMARIZE THIS:" in u]

    def prompt_for(first_child_text: str) -> tuple[str, str]:
        [u] = [u for u in tile_prompts if u.split("SUMMARIZE THIS:", 1)[1].startswith("\n" + first_child_text + "\n")]
        background, content = u.split("SUMMARIZE THIS:", 1)
        return background, content

    _, content16_0 = prompt_for(dofm.GAP)                   # (16,0): its first child is (4,0)
    assert drafting not in content16_0
    assert (4, 0) in dofm.grounding_cover(16, mode="tile", build_rank=16), "(4,0) grounds (16,1)"
    background16_1, _ = prompt_for(dg.tiles[(4, 4)])        # (16,1): its first child is (4,4)
    assert background16_1.startswith("BACKGROUND:\n" + dofm.GAP) and drafting not in background16_1


# ---- the embedder --------------------------------------------------------------------------------------

def test_the_embedder_is_called_once_per_passing_block_and_never_for_a_missed_one(world):
    world.stubs.fail_step, world.stubs.empty_step = 6, 5
    world.run(8, interrupt=2)
    rows = buffer_rows(world.buf)
    passing = [r for r in rows if r["status"] == "passing"]
    missed = [r for r in rows if r["status"] == "missed"]
    assert len(missed) == 3 and len(passing) == 7
    assert all(len(texts) == 1 for texts in world.stubs.embedded), "one text per call, one call per block"
    assert sorted(t for [t] in world.stubs.embedded) == sorted(r["text"] for r in passing)
    assert all(r["embedder"] is None for r in missed)


# ---- the cap -------------------------------------------------------------------------------------------

def test_the_embedder_counts_toward_the_runs_own_limit_like_every_call(world, monkeypatch):
    """The real `Llm.embed` and `_call`, with the endpoint answered in-process. A run's
    limit is 4 × its own work, every call counted the same; DT_MODEL_CALL_CAP (5 here) does not stop it,
    so this pass narrates all 8 exchanges and counts the embedder's calls with the
    narrator's toward the run's limit."""
    monkeypatch.setattr(narrate.Llm, "embed", REAL_EMBED)  # the real embedder call, not the stub
    sent: list[str] = []

    class Reply:
        def __init__(self, body):
            self.body = body

        def read(self):
            return json.dumps(self.body).encode()

    def urlopen(req, timeout=None):
        body = json.loads(req.data)
        if "input" in body:
            sent.append("embedder")
            return Reply({"data": [{"index": 0, "embedding": vec_of(body["input"][0])}]})
        sent.append("narrator")
        return Reply({"choices": [{"message": {"content": "Narrated."}}]})

    monkeypatch.setattr(narrate, "_send", urlopen)
    monkeypatch.setenv("DT_MODEL_CALL_CAP", "5")
    narrate.CALLS.clear()
    narrate.clear_job_limit()
    store.upsert_rows(world.db, "raw", Raw, raw_rows(8))
    try:
        dg = dofm.digest_forward(SESSION, db=world.db, concurrency=1)
        assert (narrate.CALLS["narrator"], narrate.CALLS["summarizer"], narrate.CALLS["embedder"]) == \
            (8, dg.plan["tiles"], dg.plan["embeds"]), narrate.CALLS
        assert narrate.calls_made() == len(sent) <= 4 * dg.plan["calls"], "every call counted, within the run's limit"
        assert sorted(r["beat"]["seq"] for r in buffer_rows(world.buf) if r.get("beat")) == list(range(8))
        assert "embedder" in narrate.call_report().splitlines()[-1]
    finally:
        narrate.CALLS.clear()
        narrate.clear_job_limit()


# ================================================================================================
# turn 2: what is built, read live
# ================================================================================================

def _version(base: str) -> int:
    return lance.dataset(f"{base}/hot_buffer").version


def _placed(rows: list[dict]) -> set[tuple[int, int]]:
    return {(0, r["beat"]["seq"]) if r["beat"] else (r["tile"]["rank"], r["tile"]["seq"]) for r in rows}


def test_a_pass_run_twice_without_a_flush_calls_nothing_and_writes_nothing(world):
    home = home_versions(world.buf)
    first = world.run(8, top=True)
    calls, embedded, v = len(world.stubs.calls), len(world.stubs.embedded), _version(world.buf)
    again = world.run(8, top=True, run_id=first.run_id)
    assert again.cost.model_calls == 0 and len(world.stubs.calls) == calls and len(world.stubs.embedded) == embedded
    assert _version(world.buf) == v and again.cost.writes == {}, "nothing written the second time"
    assert again.cost.read_rows == {}, "and no block text taken"
    assert again.cost.live_found == len(dofm.pyramid_blocks(8, complete_only=False)), "every block found live"
    assert home_versions(world.buf) == home


def test_a_session_grown_by_four_builds_only_its_new_beats_and_the_tiles_whose_spans_changed(world):
    home = home_versions(world.buf)
    first = world.run(18, top=True)                        # r4 #4 and r16 #1 cover partial spans (hi 17)
    n1 = len(buffer_rows(world.buf))
    grown = world.run(22, top=True, run_id=first.run_id)
    rows = buffer_rows(world.buf)
    new = rows[n1:]
    assert _placed(new) == {(0, 18), (0, 19), (0, 20), (0, 21), (4, 4), (4, 5), (16, 1)}
    assert len(new) == 7 and grown.cost.deleted == 0
    assert grown.cost.model_calls == 14, "4 beats and 3 tiles, each its call and its vector"
    for (R, k), hi in (((4, 4), 19), ((16, 1), 21)):
        nid = dofm.block_node_id(grown._tile_id(R, k))
        mine = [r for r in rows if r["node_id"] == nid]
        assert [r["tile"]["hi"] for r in mine] == [17, hi], "the boundary tile twice, under one node id"
        [live] = hb.live_nodes([nid])
        assert live.block.hi == hi and live.source.instance == mine[-1]["instance_id"], "the newer is read"
    assert home_versions(world.buf) == home, "the pass wrote none of the five block tables"
    assert "home block tables written: none" in grown.cost.line()


def test_a_stale_tile_that_is_not_rebuilt_is_removed(world):
    first = world.run(18, top=True)                        # (4,4) and (16,1) over partial spans
    second = world.run(19, run_id=first.run_id)            # the realtime pace: only full spans are built
    gone = [dofm.block_node_id(first._tile_id(R, k)) for R, k in ((4, 4), (16, 1))]
    removals = [r for r in buffer_rows(world.buf) if r["deleted"]]
    assert sorted(r["node_id"] for r in removals) == sorted(gone) and second.cost.deleted == 2
    assert all(r["ready"] and r["text"] is None for r in removals)
    assert hb.live_nodes(gone) == [], "no read sees a removed tile"
    assert _placed([r for r in buffer_rows(world.buf) if not r["deleted"]][-1:]) == {(0, 18)}
    third = world.run(19, run_id=first.run_id)
    assert third.cost.model_calls == 0 and third.cost.deleted == 0, "removed once"


def test_clean_removes_every_tile_of_the_run_and_the_pass_builds_them_again(world):
    first = world.run(8)
    v = _version(world.buf)
    again = world.run(8, run_id=first.run_id, clean=True)
    new = buffer_rows(world.buf)[10:]
    assert [r["deleted"] for r in new] == [True, True, False, False], "one removal each, then the rebuilds"
    assert _version(world.buf) == v + 3, "the two removals in one write, then one write per tile"
    assert again.cost.model_calls == 4, "two tiles; no beat is touched"
    assert {n.node.id for n in hb.live_nodes([r["node_id"] for r in new])} == {r["node_id"] for r in new}


def test_an_embedder_error_writes_the_block_not_ready_and_the_pass_goes_on(world):
    world.stubs.embed_fail = "Narrated step 3."
    dg = world.run(8)
    rows = by_block(buffer_rows(world.buf))
    b3 = rows[dofm.beat_id(SESSION, 3)]
    assert (b3["ready"], b3["status"], b3["reason"], b3["embedder"]) == (False, "passing", None, None)
    assert b3["text"] == "Narrated step 3." and b3["beat"]["seq"] == 3
    assert len(rows) == 10 and all(r["ready"] for k, r in rows.items() if k != b3["block_id"]), "the pass went on"
    [err] = world.db.open_table("parse_error").search().where("kind = 'embed_failed'").to_list()
    assert (err["signal"], err["tile_id"], err["text"], err["outcome"]) == (
        "no vector: embedder error: RuntimeError: embedder down", b3["block_id"], "Narrated step 3.", "not_ready")
    assert hb.live_nodes([b3["node_id"]]) == [], "not ready: no read sees it yet"
    [t0] = [r for r in rows.values() if r["object_kind"] == "tile" and r["tile"]["seq"] == 0]
    assert t0["status"] == "passing" and dg.status[(0, 3)] == "passing"
    # the second pass counts it as built: its text exists
    calls, v = len(world.stubs.calls), _version(world.buf)
    again = world.run(8, run_id=dg.run_id)
    assert again.cost.model_calls == 0 and len(world.stubs.calls) == calls and _version(world.buf) == v
    assert (0, 3) in again.existing_blocks()


# ================================================================================================
# turn 3: every table opened by its path (a table bucket's namespace)
# ================================================================================================

def test_the_pass_opens_every_table_by_its_path(world, tmp_path):
    """The namespace laid out as the table bucket lays it out: every table at `<base>/<name>`, no `.lance`
    suffix, the buffer and the home tables among them. `store.PathDB` opens each by its path; nothing is
    created by the tools, and the pass runs as it does on LanceDB."""
    from schema import DigestRun, NarrativeRun, ParseError
    base = world.buf                                       # one namespace: buffer, home tables, and these
    for name, model in (("raw", Raw), ("digest_run", DigestRun), ("narrative_run", NarrativeRun),
                        ("parse_error", ParseError)):
        lance.write_dataset(model.to_arrow_schema().empty_table(), f"{base}/{name}")
    lance.write_dataset(pa.Table.from_pylist(raw_rows(8), schema=Raw.to_arrow_schema()), f"{base}/raw", mode="append")
    db = store.PathDB(base, None)
    assert "raw" in store.table_names(db) and "nothing" not in store.table_names(db)
    with pytest.raises(SystemExit, match="declared through its catalog"):
        db.create_table("session_cache", schema=None)
    with pytest.raises(ValueError, match="Table 'nothing' was not found"):
        db.open_table("nothing")
    dg = dofm.digest_forward(SESSION, call=world.stubs.call, db=db, concurrency=4)
    assert len(buffer_rows(base)) == 10 and dg.cost.writes["hot_buffer"] == 10
    assert [r["run_id"] for r in lance.dataset(f"{base}/digest_run").to_table().to_pylist()] == [dg.run_id]
    roles = {r["role"] for r in lance.dataset(f"{base}/narrative_run").to_table().to_pylist()}
    assert roles == {"narrator", "summarizer", "embedder"}
    assert not list(pathlib.Path(base).glob("*.lance")), "no table made by name"
    again = dofm.digest_forward(SESSION, run_id=dg.run_id, call=world.stubs.call, db=db, concurrency=4)
    assert again.cost.model_calls == 0
