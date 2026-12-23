"""The Hot Buffer's three writes from the tools (hot_buffer.py), offline.

Offline: a LOCAL directory holding a `hot_buffer` of the store crate's layout (part 6 of the spike, three
wide here), a `flush_log`, and the three home tables a removal's signals are found in. No S3, no model.

    cd inputs/tools && uv run --offline --no-project --with lancedb==0.37.1 --with pylance==10.0.0 \\
        --with pyarrow==25.0.1 --with pytest==9.1.1 python -m pytest test_hot_buffer.py -q

The layout is the store crate's (`buffer_layouts`); the one written here is a fixture of it, and the
writes take their columns from the table they open, as they do on the dev store. The round trip against
the Rust reads and flush is the spike's demonstration (walkthrough step 20).
"""
from __future__ import annotations

import json
import uuid

import lance
import pyarrow as pa
import pytest

import hot_buffer as hb

W = 3


def _s(n, null=True):
    return pa.field(n, pa.string(), null)


def buffer_schema() -> pa.Schema:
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
    fields += [_s("object_kind"), pa.field("embedder", pa.list_(pa.field("item", pa.float32(), True), W), True),
               _s("embedder_setup"), _s("embedder_status"), pa.field("beat", beat, True), pa.field("tile", tile, True),
               pa.field("edges", pa.list_(pa.field("item", edge, True)), False),
               _s("task_type", False), _s("setup"), _s("writer", False), _s("written_at", False)]
    return pa.schema(fields)


@pytest.fixture
def store(tmp_path, monkeypatch):
    base = str(tmp_path)
    monkeypatch.setattr(hb, "location", lambda: (base, None))
    lance.write_dataset(buffer_schema().empty_table(), f"{base}/hot_buffer")
    log = pa.schema([_s(c, False) for c in ("flush_id", "started", "finished", "version", "landed")]
                    + [pa.field("checked_in", pa.int64(), False)] + [_s(c, False) for c in ("missed", "left")])
    lance.write_dataset(log.empty_table(), f"{base}/flush_log")
    # home: one beat (s/000037) and one concept, as a removal's signals find them
    lance.write_dataset(pa.table({"id": ["object:narration:h/000037", "concept:x"],
                                  "block_id": ["narration:h/000037", None]}), f"{base}/nodes")
    lance.write_dataset(pa.table({"id": ["narration:h/000037"], "session": ["h"], "seq": [37]}), f"{base}/session_cache")
    lance.write_dataset(pa.table({"id": pa.array([], pa.string()), "session": pa.array([], pa.string()),
                                  "rank": pa.array([], pa.int64()), "seq": pa.array([], pa.int64())}),
                        f"{base}/narrative_summary")
    return base


def rows(base):
    return sorted(lance.dataset(f"{base}/hot_buffer").to_table().to_pylist(), key=lambda r: r["instance_id"])


def version(base):
    return lance.dataset(f"{base}/hot_buffer").version


def prov():
    return hb.Provenance("narrator", "setup_a", "test")


def beat(seq: int, ready: bool = True, session: str = "s") -> hb.Instance:
    bid = f"narration:{session}/{seq:06d}"
    return hb.Instance(
        node=hb.NodeRecord(id=f"object:{bid}", category="object", text="a beat", block_id=bid),
        object_kind="beat",
        vectors={"embedder": hb.Embedding([1.0, 0.0, 0.0], "s1")},
        block=hb.BeatRecord(bid, session, "f", seq, "a beat", "t", seq * 2, seq * 2 + 1),
        edges=[hb.EdgeRecord(f"object:{bid}|mentions|concept:x", f"object:{bid}", "concept:x", "mentions", 0.5)],
        ready=ready, provenance=prov())


def tile(rank: int, seq: int) -> hb.Instance:
    tid = f"tile:s-{rank}-{seq}"
    return hb.Instance(
        node=hb.NodeRecord(id=f"object:{tid}", category="object", block_id=tid), object_kind="tile",
        vectors={"embedder": hb.Embedding([0.0, 1.0, 0.0])},
        block=hb.TileRecord(tid, "s", "", "r", rank, seq, seq * rank, seq * rank + 1, "a tile", ["a", "b"], "t", "run"),
        ready=True, provenance=prov())


def sig(pairs, session="s"):
    return [hb.AncestorSignal(session, r, i) for r, i in pairs]


# ---- ids and signals -------------------------------------------------------------------------------

def test_ids_are_uuid_v7_lower_case_and_always_grow():
    ids = [hb.uuid7() for _ in range(3000)]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)
    u = uuid.UUID(ids[0])
    assert u.version == 7 and u.variant == uuid.RFC_4122 and ids[0] == ids[0].lower()
    assert abs((u.int >> 80) - __import__("time").time_ns() // 1_000_000) < 60_000


def test_a_beat_signals_one_tile_per_rank_and_a_tile_every_rank_above():
    assert hb.beat_signals("s", 16) == sig([(4, 4), (16, 1), (64, 0), (256, 0), (1024, 0)])
    assert hb.beat_signals("s", 154) == sig([(4, 38), (16, 9), (64, 2), (256, 0), (1024, 0)])
    assert hb.tile_signals("s", 4, 4) == sig([(16, 1), (64, 0), (256, 0), (1024, 0)])
    assert hb.tile_signals("s", 16, 9) == sig([(64, 2), (256, 0), (1024, 0)])
    assert hb.tile_signals("s", 1024, 0) == []


# ---- the refusals ------------------------------------------------------------------------------------

def refused(store, change) -> str:
    i = beat(2)
    change(i)
    v = version(store)
    with pytest.raises(hb.Refused) as e:
        hb.write_instances([beat(0), i])
    assert version(store) == v, "a refused write writes nothing"
    assert "instance 1" in str(e.value)
    return str(e.value)


def _tile_block(i):
    i.block = tile(4, 0).block


def _tile_kind(i):
    i.object_kind = "tile"
    i.block = tile(4, 0).block


def _missed_with_vector(i):
    i.status, i.reason = hb.MISSED, "empty model answer"


def _missed_without_reason(i):
    i.status, i.ready = hb.MISSED, False
    i.vectors.clear()


def _stray_edge(i):
    i.edges.append(hb.EdgeRecord("a|next|b", "a", "b", "next"))


@pytest.mark.parametrize("change, message", [
    (lambda i: setattr(i.node, "id", " "), "the node id is empty"),
    (lambda i: setattr(i.node, "category", ""), "the node's category is empty"),
    (lambda i: setattr(i.node, "category", "concept"), "object_kind beat on a node of category 'concept'"),
    (lambda i: setattr(i, "object_kind", "document"), "a beat block on a node whose object_kind is document"),
    (lambda i: setattr(i.node, "block_id", "narration:s/000099"), "is not the node's block_id"),
    (_tile_block, "a tile block on a node whose object_kind is beat"),
    (_tile_kind, "the tile's id 'tile:s-4-0' is not the node's block_id"),
    (lambda i: i.vectors.__setitem__("image_embedder", hb.Embedding([0.0] * W)), "no vector column 'image_embedder'; its vector columns are: embedder (3 wide)"),
    (lambda i: setattr(i.vectors["embedder"], "vector", [0.0] * 5), "a vector of 5 values for embedder; the column is 3 wide"),
    (_missed_with_vector, "a missed instance carries a vector"),
    (_missed_without_reason, "a missed instance without a reason"),
    (lambda i: setattr(i, "reason", "why"), "a reason on a passing instance"),
    (_stray_edge, "the edge 'a|next|b' has neither end at the node"),
    (lambda i: i.vectors.clear(), "written ready but not complete: no vector in embedder"),
    (lambda i: setattr(i, "block", None), "written ready but not complete: no block: its beat"),
])
def test_every_refusal_of_write_instances_names_the_instance_and_the_rule(store, change, message):
    assert message in refused(store, change)


# ---- the writes --------------------------------------------------------------------------------------

def test_a_write_appends_one_row_per_instance_in_one_commit_and_signals_what_is_ready(store):
    v0 = version(store)
    w = hb.write_instances([beat(16, ready=False), tile(4, 4)])
    assert w.version == v0 + 1 == version(store)
    assert len(w.instances) == 2 and w.instances[0] < w.instances[1]
    assert w.signals == sig([(16, 1), (64, 0), (256, 0), (1024, 0)]), "only the ready tile signals"
    r = rows(store)
    assert [x["ready"] for x in r] == [False, True]
    b = r[0]
    assert b["node_id"] == "object:narration:s/000016" and b["status"] == "passing" and not b["deleted"]
    assert b["beat"]["seq"] == 16 and b["tile"] is None and b["embedder"] == pytest.approx([1.0, 0.0, 0.0])
    assert b["embedder_setup"] == "s1" and b["embedder_status"] == "current"
    assert b["edges"][0]["dst"] == "concept:x" and b["edges"][0]["valence"] == 0.5
    assert (b["task_type"], b["setup"], b["writer"]) == ("narrator", "setup_a", "test")
    assert r[1]["tile"]["children"] == ["a", "b"] and r[1]["beat"] is None


def test_a_missed_block_is_written_complete_with_its_reason_and_no_vector(store):
    i = beat(3)
    i.status, i.reason = hb.MISSED, "interrupted"
    i.vectors.clear()
    hb.write_instances([i])
    r = rows(store)[0]
    assert (r["status"], r["reason"], r["embedder"], r["ready"]) == ("missed", "interrupted", None, True)


def test_mark_ready_sets_ready_once_signals_and_names_what_it_does_not_hold(store):
    w = hb.write_instances([beat(16, ready=False)])
    gone = "01990000-0000-7000-8000-000000000000"
    m = hb.mark_ready([w.instances[0], gone])
    assert m.version == w.version + 1
    assert m.instances == w.instances and m.not_found == [gone]
    assert m.signals == sig([(4, 4), (16, 1), (64, 0), (256, 0), (1024, 0)])
    again = hb.mark_ready(w.instances)
    assert again.version == m.version and again.signals == [], "ready twice changes nothing"
    assert rows(store)[0]["ready"] is True


def test_mark_ready_refuses_an_incomplete_instance_before_changing_anything(store):
    i = beat(17, ready=False)
    i.vectors.clear()
    w = hb.write_instances([i])
    with pytest.raises(hb.Refused, match="is not complete: no vector in embedder"):
        hb.mark_ready(w.instances)
    assert version(store) == w.version and rows(store)[0]["ready"] is False


def test_a_removal_is_ready_deleted_and_carries_nothing_but_its_id(store):
    hb.write_instances([beat(16)])
    d = hb.delete_nodes(["object:narration:s/000016", "concept:x", "object:narration:h/000037"], prov())
    assert len(d.instances) == 3
    # the buffered beat, and the beat only home holds (found through its block_id)
    assert d.signals == sorted(set(sig([(4, 4), (16, 1), (64, 0), (256, 0), (1024, 0)])
                                   + sig([(4, 9), (16, 2), (64, 0), (256, 0), (1024, 0)], "h")))
    removals = [r for r in rows(store) if r["deleted"]]
    assert len(removals) == 3
    for r in removals:
        assert r["ready"] and r["text"] is None and r["category"] is None and r["beat"] is None
        assert r["embedder"] is None and r["edges"] == [] and r["task_type"] == "narrator"


def test_a_removal_is_refused_for_an_empty_or_repeated_node_id(store):
    with pytest.raises(hb.Refused, match="a node id is empty"):
        hb.delete_nodes([""], prov())
    with pytest.raises(hb.Refused, match="given twice"):
        hb.delete_nodes(["concept:x", "concept:x"], prov())


def test_a_removal_reads_home_at_the_last_flush(store):
    # a flush-log row pinning session_cache before the beat was there: the beat is not found, no signal
    lance.write_dataset(pa.table({"id": ["narration:h/000038"], "session": ["h"], "seq": [38]}),
                        f"{store}/session_cache", mode="append")
    pin = {"session_cache": 1, "nodes": 1, "narrative_summary": 1}
    log = lance.dataset(f"{store}/flush_log")
    lance.write_dataset(pa.Table.from_pylist([{
        "flush_id": hb.uuid7(), "started": "t", "finished": "t", "version": json.dumps(pin), "landed": "{}",
        "checked_in": 0, "missed": "[]", "left": "[]"}], schema=log.schema), f"{store}/flush_log", mode="append")
    lance.write_dataset(pa.table({"id": ["object:narration:h/000038"], "block_id": ["narration:h/000038"]}),
                        f"{store}/nodes", mode="append")
    d = hb.delete_nodes(["object:narration:h/000038"], prov())
    assert d.signals == [], "home at the pin does not hold the node yet"


# ---- the live reads (turn 6) ---------------------------------------------------------------------------

B1, B2, B3 = "object:narration:s/000001", "object:narration:s/000002", "object:narration:s/000003"


def _nodes_schema():
    return pa.schema([_s(c, c not in ("id",)) for c in ("id", "category", "modality", "text", "title", "asset_ref",
                                                          "project", "ts_first", "ts_last", "meta", "run_id",
                                                          "read_by", "block_id", "default_embedding")]
                     + [pa.field(c, pa.float64(), True) for c in ("x", "y", "x3", "y3", "z3")])


@pytest.fixture
def home(store):
    """Home: passing beats 1 and 2, a missed beat 5, a node naming a block home does not hold, concepts x
    and y; one map row each (beat 5's with no vector); three edges."""
    base = store

    def node(i, cat, text, block=None):
        return {"id": i, "category": cat, "modality": "text", "text": text, "title": text, "asset_ref": "",
                "project": "", "ts_first": "", "ts_last": "", "meta": "{}", "run_id": None, "read_by": None,
                "block_id": block, "default_embedding": "embedder", "x": 0.0, "y": 0.0, "x3": 0.0, "y3": 0.0, "z3": 0.0}
    nodes = [node(B1, "object", "home one", "narration:s/000001"), node(B2, "object", "home two", "narration:s/000002"),
             node("object:narration:s/000005", "object", "(no output)", "narration:s/000005"),
             node("object:narration:s/000006", "object", "no block row", "narration:s/000006"),
             node("concept:x", "concept", "x"), node("concept:y", "concept", "y")]
    lance.write_dataset(pa.Table.from_pylist(nodes, schema=_nodes_schema()), f"{base}/nodes", mode="overwrite")
    beats = [{"id": f"narration:s/00000{n}", "session": "s", "fingerprint": "f", "seq": n, "text": t, "ts": "",
              "first_seq": n, "last_seq": n, "run_id": None, "status": st}
             for n, t, st in ((1, "home one", "passing"), (2, "home two", "passing"), (5, "(no output)", "missed"))]
    lance.write_dataset(pa.Table.from_pylist(beats), f"{base}/session_cache", mode="overwrite")
    vec = pa.list_(pa.field("item", pa.float32(), True), W)
    map_schema = pa.schema([_s("node_id", False), _s("category", False), _s("object_kind"), _s("modality", False),
                            pa.field("embedder", vec, True), _s("embedder_setup"), _s("embedder_status"), _s("ts", False)])
    m = lambda i, c, k, v: {"node_id": i, "category": c, "object_kind": k, "modality": "text", "embedder": v,
                            "embedder_setup": None, "embedder_status": "current" if v else None, "ts": ""}
    lance.write_dataset(pa.Table.from_pylist([
        m(B1, "object", "beat", [1.0, 0.0, 0.0]), m(B2, "object", "beat", [0.0, 1.0, 0.0]),
        m("object:narration:s/000005", "object", "beat", None), m("object:narration:s/000006", "object", "beat", [0.5, 0.5, 0.5]),
        m("concept:x", "concept", None, [0.0, 0.0, 1.0]), m("concept:y", "concept", None, [0.8, 0.6, 0.0])],
        schema=map_schema), f"{base}/node_embedding")
    e = lambda s, r, d: {"id": f"{s}|{r}|{d}", "src": s, "dst": d, "relation": r, "valence": 0.1, "hot": 0.0,
                         "central": 0.0, "ts": "", "source_session": "s"}
    lance.write_dataset(pa.Table.from_pylist([e(B1, "mentions", "concept:x"), e(B2, "mentions", "concept:x"),
                                              e("concept:x", "rel", "concept:y")]), f"{base}/edges")
    return base


def src(n):
    return (n.node.id, str(n.source).split(" ")[0], n.status)


def edited(seq, text, v, ready=True):
    i = beat(seq, ready=ready)
    i.node.text = text
    i.vectors["embedder"].vector = v
    return i


def missed_beat(seq, reason="interrupted"):
    i = beat(seq)
    i.status, i.reason = hb.MISSED, reason
    i.vectors.clear()
    i.node.text = "(no output)"
    return i


def test_live_nodes_covers_every_case_of_the_promise(home):
    ids = [B1, B2, B3, "object:narration:s/000005", "object:narration:s/000006", "concept:x", "concept:y",
           "concept:nowhere", B1]
    # nothing in the buffer: home, with its status; a node whose block home lacks is not passing
    got = [src(n) for n in hb.live_nodes(ids)]
    assert got == [(B1, "home", "passing"), (B2, "home", "passing"), ("object:narration:s/000005", "home", "missed"),
                   ("object:narration:s/000006", "home", "missed"), ("concept:x", "home", "passing"),
                   ("concept:y", "home", "passing")]
    # building: unseen; ready: live; the newer of two ready wins
    w = hb.write_instances([edited(1, "buffer one", [0.9, 0.1, 0.0], ready=False)])
    assert hb.live_nodes([B1])[0].source == hb.HOME
    hb.mark_ready(w.instances)
    assert hb.live_nodes([B1])[0].node.text == "buffer one"
    w2 = hb.write_instances([edited(1, "buffer one, again", [0.95, 0.05, 0.0])])
    n = hb.live_nodes([B1])[0]
    assert (n.node.text, n.source) == ("buffer one, again", hb.Source("buffer", w2.instances[0]))
    # missed: hidden behind a passing home row; shown where home has none, or has it missed
    m = hb.write_instances([missed_beat(2), missed_beat(3), missed_beat(5)])
    got = {n.node.id: (str(n.source).split(" ")[0], n.status) for n in hb.live_nodes(ids)}
    assert got[B2] == ("home", "passing")
    assert got[B3] == ("buffer", "missed") and got["object:narration:s/000005"] == ("buffer", "missed")
    # deleted: nothing; nowhere: nothing; asked twice: once, in the order asked
    hb.delete_nodes(["concept:y"], prov())
    order = [n.node.id for n in hb.live_nodes(ids)]
    assert order == [B1, B2, B3, "object:narration:s/000005", "object:narration:s/000006", "concept:x"]
    assert hb.live_nodes([B3])[0].block.seq == 3 and m.instances


def test_live_vectors_lay_the_winner_over_home_and_give_none_for_a_missed_instance(home):
    hb.write_instances([edited(1, "buffer one", [0.9, 0.1, 0.0]), missed_beat(3)])
    v = {r.node_id: r for r in hb.live_vectors([B1, B2, B3, "concept:x"])}
    assert set(v) == {B1, B2, "concept:x"}
    assert v[B1].vectors["embedder"].vector == pytest.approx([0.9, 0.1, 0.0])
    assert v[B2].vectors["embedder"].vector == pytest.approx([0.0, 1.0, 0.0])


def test_live_edges_one_per_id_the_buffer_copy_winning_and_none_to_a_deleted_node(home):
    hb.write_instances([edited(1, "buffer one", [0.9, 0.1, 0.0])])
    e = hb.live_edges(["concept:x"])
    assert [x.id for x in e] == sorted(x.id for x in e) and len(e) == 3
    assert next(x for x in e if x.src == B1).valence == 0.5, "the buffer's copy"
    hb.delete_nodes(["concept:y"], prov())
    assert all(x.dst != "concept:y" for x in hb.live_edges(["concept:x", "concept:y"]))


def test_live_nearest_takes_the_buffer_in_place_of_home_and_stays_k_long(home):
    w = hb.write_instances([edited(1, "buffer one", [0.9, 0.1, 0.0]), missed_beat(3)])
    hits = hb.live_nearest("embedder", [1.0, 0.0, 0.0], hb.MapFilter(), 3)
    assert len(hits) == 3
    assert (hits[0].hit.node_id, hits[0].source) == (B1, hb.Source("buffer", w.instances[0]))
    assert hits[0].hit.distance == pytest.approx(hb.cosine_distance([1.0, 0.0, 0.0], [0.9, 0.1, 0.0]))
    assert [h.hit.node_id for h in hits].count(B1) == 1
    beats = hb.live_nearest("embedder", [1.0, 0.0, 0.0], hb.MapFilter(object_kinds=["beat"]), 5)
    assert [h.hit.node_id for h in beats] == [B1, "object:narration:s/000006", B2], "no missed block, beats only"
    hb.delete_nodes(["concept:y"], prov())
    hits = hb.live_nearest("embedder", [0.8, 0.6, 0.0], hb.MapFilter(), 3)
    assert len(hits) == 3 and all(h.hit.node_id != "concept:y" for h in hits)
    with pytest.raises(hb.Refused, match="2 values; the map's embedder column is 3 wide"):
        hb.live_nearest("embedder", [1.0, 0.0], hb.MapFilter(), 3)
    with pytest.raises(hb.Refused, match="no column for the embedding task type 'image_embedder'"):
        hb.live_nearest("image_embedder", [1.0, 0.0, 0.0], hb.MapFilter(), 3)


def test_home_is_read_at_the_last_flush(home):
    assert hb.last_flush() is None
    pin = {"nodes": lance.dataset(f"{home}/nodes").version}
    log = lance.dataset(f"{home}/flush_log")
    lance.write_dataset(pa.Table.from_pylist([{
        "flush_id": hb.uuid7(), "started": "t", "finished": "t", "version": json.dumps(pin), "landed": "{}",
        "checked_in": 0, "missed": "[]", "left": "[]"}], schema=log.schema), f"{home}/flush_log", mode="append")
    later = {**{f.name: None for f in _nodes_schema()}, "id": "concept:later", "category": "concept",
             "modality": "text", "text": "later", "default_embedding": "embedder"}
    lance.write_dataset(pa.Table.from_pylist([later], schema=_nodes_schema()), f"{home}/nodes", mode="append")
    assert hb.last_flush() == pin
    assert hb.live_nodes(["concept:later"]) == [], "home is read at the pin"


def test_the_distance_is_the_store_crates_one_minus_cos():
    assert hb.cosine_distance([1.0, 0.0], [1.0, 0.0]) == pytest.approx(0.0)
    assert hb.cosine_distance([1.0, 0.0], [0.0, 1.0]) == pytest.approx(1.0)
    assert hb.cosine_distance([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(2.0)
    assert hb.filter_sql("embedder", hb.MapFilter(categories=["object"], object_kinds=["beat"])) == \
        "embedder_status = 'current' AND category IN ('object') AND object_kind IN ('beat')"
