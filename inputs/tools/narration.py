"""narration.py — the narrator's pull functions: narration beats, read by session and position.

Every tool that reads the memory finds a session's beats here, and nowhere else. A read names a
session and a position (or a range of them), never a model, a task type or a fingerprint, and the
answer carries none: one narration beat per position, with its status.

**The rule at one position** — the same one the store crate's `store::narration` keeps in Rust:

  * rows are first made one per `id`, the last row read winning;
  * if any row passes, the passing row whose provenance record has the latest `narrative_run.created`
    wins; if none passes, the missed row chosen the same way, marked missed;
  * equal `created` goes to the greater fingerprint; a fingerprint with no `narrative_run` row counts
    as oldest.

**Status** is decided from the text alone: missed is an empty text, or exactly one of the three texts
a block holds when it produced nothing; everything else passes.

The fingerprint and its `narrative_run` row stay on every row as provenance. Only
`beats_over_recipe` filters by one, and no default read calls it.

Every beat or tile returned is the stored row as a dict, untouched, with a `status` key added.
"""
from __future__ import annotations

import store

PASSING, MISSED = "passing", "missed"
NO_OUTPUT = "(no output)"
INTERRUPTED = "(interrupted — nothing to narrate)"
GAP = "[gap: this block could not be summarised and is unintelligible — see parse_error]"  # dofm imports it from here

_MISSED_TEXTS = frozenset((NO_OUTPUT, INTERRUPTED, GAP))

#: The most rows one read pulls. A session's beats are in the thousands at most.
_ALL = 2_000_000

#: The provenance order, per connection: fingerprint -> `narrative_run.created`. A handful of rows,
#: read once and read again only when a row names a fingerprint the held order does not have.
_ORDER: dict[int, tuple[object, dict[str, str]]] = {}


def status(text: str) -> str:
    """`missed` when `text`, trimmed, is empty or is exactly one of the three texts above; else `passing`."""
    t = (text or "").strip()
    return MISSED if not t or t in _MISSED_TEXTS else PASSING


def _key(row: dict, made_at: dict[str, str]) -> tuple:
    fp = row.get("fingerprint") or ""
    return (fp in made_at, made_at.get(fp, ""), fp)


def resolve(rows: list[dict], made_at: dict[str, str]) -> dict | None:
    """The beat that satisfies one position, from every row stored there. `made_at` maps a provenance
    fingerprint to its `narrative_run.created`. None for no rows."""
    by_id: dict[str, dict] = {}
    for r in rows:
        by_id[r["id"]] = r                      # the last row read wins
    if not by_id:
        return None
    rows = list(by_id.values())
    passing = [r for r in rows if status(r.get("text", "")) == PASSING]
    pool, st = (passing, PASSING) if passing else (rows, MISSED)
    best = max(pool, key=lambda r: _key(r, made_at))
    return dict(best, status=st)


# ---- the store side --------------------------------------------------------------------------
#
# **On a table bucket every read here is live.** The store the tools open is a
# `store.PathDB` there, and the beats and tiles are read through the Hot Buffer's live reads
# (`hot_buffer.live_blocks`): home at the last flush with the buffer's ready instances over it, so a block
# narrate wrote a moment ago is read now, not an hour later. A table bucket holds one beat per position
# (`narration:<session>/<seq>`), so the provenance rule below has nothing left to choose between there;
# a plain store is read by it as before.

def _live(db) -> bool:
    return isinstance(db, store.PathDB)


def _hb():
    import hot_buffer
    return hot_buffer


def _beat_id(session: str, seq: int) -> str:
    """A beat's id on a table bucket: by task type and position (`dofm.beat_id`)."""
    return f"narration:{session}/{int(seq):06d}"


def _live_beat(lb) -> dict:
    b = lb.block
    return {"id": b.id, "session": b.session, "fingerprint": b.fingerprint, "seq": b.seq, "text": b.text,
            "ts": b.ts, "first_seq": b.first_seq, "last_seq": b.last_seq, "run_id": b.run_id, "status": lb.status}


def _live_tile(lb) -> dict:
    return dict(vars(lb.block), status=lb.status)


def _live_beats(session: str, ids: list[str] | None = None) -> list[dict]:
    got = _hb().live_blocks(session=session, ids=ids, tiles=False)
    return [_live_beat(b) for b in got]

def _q(value) -> str:
    """One SQL string literal; a value carrying a quote is refused, as the Rust `sql_str` refuses it."""
    s = str(value)
    if "'" in s or '"' in s:
        raise ValueError(f"unexpected quote in {s!r}")
    return f"'{s}'"


def _tables(db) -> set[str]:
    return set(store.table_names(db))


def _read_order(db) -> dict[str, str]:
    if "narrative_run" not in _tables(db):
        return {}
    rows = (db.open_table("narrative_run").search().select(["fingerprint", "created"])
            .limit(100_000).to_arrow().to_pylist())
    return {r["fingerprint"]: r.get("created") or "" for r in rows}


def made_at(db, fingerprints=()) -> dict[str, str]:
    """The provenance order held for this connection, read again when a fingerprint in `fingerprints`
    is not in it."""
    held = _ORDER.get(id(db))
    if held is None or held[0] is not db or any(fp and fp not in held[1] for fp in fingerprints):
        held = (db, _read_order(db))
        _ORDER[id(db)] = held
    return held[1]


def _beat_rows(db, where: str, columns: list[str] | None = None) -> list[dict]:
    if "session_cache" not in _tables(db):
        return []
    q = db.open_table("session_cache").search().where(where)
    if columns:
        q = q.select(columns)
    return q.limit(_ALL).to_arrow().to_pylist()


def _by_position(db, rows: list[dict]) -> dict[int, dict]:
    order = made_at(db, {r.get("fingerprint") or "" for r in rows})
    groups: dict[int, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["seq"], []).append(r)
    return {seq: resolve(g, order) for seq, g in groups.items()}


def beat_at(db, session: str, seq: int) -> dict | None:
    """The beat at one position of a session."""
    return beats_at(db, session, [seq]).get(int(seq))


def beats_at(db, session: str, seqs) -> dict[int, dict]:
    """The beats at the named positions, one query per 500; a position with no beat is absent."""
    seqs = sorted({int(s) for s in seqs})
    if _live(db):
        return {b["seq"]: b for b in _live_beats(session, [_beat_id(session, s) for s in seqs])}
    out: dict[int, dict] = {}
    for i in range(0, len(seqs), 500):
        chunk = seqs[i:i + 500]
        where = f"session = {_q(session)} AND seq IN ({','.join(str(s) for s in chunk)})"
        out.update(_by_position(db, _beat_rows(db, where)))
    return out


def beats_over(db, session: str, lo: int, hi: int) -> list[dict]:
    """The beats at positions `lo..hi` (hi exclusive), in `seq` order, one per position holding any."""
    if _live(db):
        return [b for b in _live_beats(session) if int(lo) <= b["seq"] < int(hi)]
    where = f"session = {_q(session)} AND seq >= {int(lo)} AND seq < {int(hi)}"
    got = _by_position(db, _beat_rows(db, where))
    return [got[s] for s in sorted(got)]


def beats_over_recipe(db, session: str, recipe: str, lo: int, hi: int) -> list[dict]:
    """Filtered by provenance: only beats made under fingerprint `recipe`, then the same rule. No
    default read calls it."""
    if _live(db):
        return [b for b in beats_over(db, session, lo, hi) if b["fingerprint"] == recipe]
    where = (f"session = {_q(session)} AND fingerprint = {_q(recipe)} "
             f"AND seq >= {int(lo)} AND seq < {int(hi)}")
    got = _by_position(db, _beat_rows(db, where))
    return [got[s] for s in sorted(got)]


def positions(db, session: str) -> set[int]:
    """Every position holding any beat, whatever made it and whatever its status."""
    if _live(db):
        return {b["seq"] for b in _live_beats(session)}
    return {r["seq"] for r in _beat_rows(db, f"session = {_q(session)}", ["seq"])}


def extent(db, session: str) -> dict:
    """How far one session's narration reaches: {"positions", "satisfied", "narrated_to"}."""
    if _live(db):
        got = _live_beats(session)
        return {"positions": len({b["seq"] for b in got}),
                "satisfied": len({b["seq"] for b in got if b["status"] == PASSING}),
                "narrated_to": max((b["last_seq"] for b in got), default=-1)}
    rows = _beat_rows(db, f"session = {_q(session)}", ["id", "fingerprint", "seq", "text", "last_seq"])
    got = _by_position(db, rows)
    return {"positions": len(got),
            "satisfied": sum(1 for b in got.values() if b["status"] == PASSING),
            "narrated_to": max((r.get("last_seq", -1) for r in rows), default=-1)}


# ---- tiles: found by run, rank and index, as their id already is -----------------------------
def _tile(rows: list[dict]) -> dict | None:
    by_id: dict[str, dict] = {}
    for r in rows:
        by_id[r["id"]] = r
    if not by_id:
        return None
    last = list(by_id.values())[-1]
    return dict(last, status=status(last.get("text", "")))


def tile_at(db, run_id: str, rank: int, seq: int) -> dict | None:
    """The tile at `(rank, seq)` of a run."""
    return tiles_at(db, run_id, [(rank, seq)]).get((int(rank), int(seq)))


def tiles_at(db, run_id: str, blocks) -> dict[tuple[int, int], dict]:
    """The tiles at the named `(rank, seq)` places of a run, one query per 200."""
    blocks = sorted({(int(r), int(s)) for r, s in blocks})
    if _live(db):
        want = set(blocks)
        return {(t.block.rank, t.block.seq): _live_tile(t)
                for t in _hb().live_blocks(run_id=run_id, beats=False) if (t.block.rank, t.block.seq) in want}
    if not blocks or "narrative_summary" not in _tables(db):
        return {}
    groups: dict[tuple[int, int], list[dict]] = {}
    for i in range(0, len(blocks), 200):
        chunk = blocks[i:i + 200]
        places = " OR ".join(f"(rank = {r} AND seq = {s})" for r, s in chunk)
        rows = (db.open_table("narrative_summary").search()
                .where(f"run_id = {_q(run_id)} AND ({places})").limit(_ALL).to_arrow().to_pylist())
        for r in rows:
            groups.setdefault((r["rank"], r["seq"]), []).append(r)
    return {b: _tile(g) for b, g in groups.items()}


def tiles_of_run(db, session: str, run_id: str) -> list[dict]:
    """Every tile of one run of a session, one per id: live on a table bucket; the rows as stored on a
    plain store."""
    if _live(db):
        return [_live_tile(t) for t in _hb().live_blocks(session=session, run_id=run_id, beats=False)]
    if "narrative_summary" not in _tables(db):
        return []
    rows = (db.open_table("narrative_summary").search()
            .where(f"session = {_q(session)} AND run_id = {_q(run_id)}").limit(_ALL).to_arrow().to_pylist())
    return list({r["id"]: dict(r, status=status(r.get("text", ""))) for r in rows}.values())


# ---- runs ------------------------------------------------------------------------------------
def newest_run(db, session: str) -> dict | None:
    """The session's `digest_run` row with the latest `created`, whatever narrated its first beats."""
    if "digest_run" not in _tables(db):
        return None
    rows = (db.open_table("digest_run").search().where(f"session = {_q(session)}")
            .limit(100_000).to_arrow().to_pylist())
    return max(rows, key=lambda r: r.get("created") or "") if rows else None
