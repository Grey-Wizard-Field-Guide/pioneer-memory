"""title_generator.py — the title generator: a title + one sentence per session, made from the blocks covering the whole session.

It reads the distiller's own cover: coarse blocks for the old part of the session, finer ones for the
recent part, every exchange accounted for. That is the same bounded tiling the distiller hands a model
when it builds a tile, and it moves the moment anything new lands.

**It used to read one block: the biggest finished one.** Bigger blocks take longer to fill, so the
biggest finished block is always the oldest — on a 1,589-exchange session that was exchanges 0-1023,
and the summary described the first part and froze there while the blocks covering the last few days
sat built and unread. The rule "a block counts only when it is full" is right for BUILDING blocks;
using it to choose which block to READ is what broke this.

**It still calls the model only when something changed** — that check was never the problem. It now
watches the newest block of the cover instead of the biggest finished one, so it fires when the
session grows rather than once per 1,024 exchanges. When nothing changed this reads one tile row and one
summary row and calls no model. When something did, it writes ONE row with a merge-insert — the
table is not rewritten (it held 733 rows; the old path read and rewrote all of them every time).

    set -a; . infra/.env; set +a
    uv run --with lancedb python title_generator.py --all        # catch up every digested session
    uv run --with lancedb python title_generator.py <session>    # one session (lazy: no-op if fresh)
    uv run --with lancedb python title_generator.py <session> --force
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone

import dofm
import narrate
import narration
import store
from schema import SessionSummary

#: The titler task type writes the title and sentence; its prompt is `prompts/titler.md` and what
#: fulfils it is the `[titler]` section of llm-roles.toml. No model is named here.
TASK_TYPE = "titler"


def _beat_ref(db, beat: dict) -> str:
    """How a summary names a beat it was made from. On a table bucket this is the beat's own id,
    `narration:<session>/<seq>` — matching the stored `top_tile_id` format so an unchanged summary is
    recognised and costs no call. On a plain store it is `beat:<seq>`."""
    return beat["id"] if narration._live(db) else f"beat:{beat['seq']}"


def _latest_run(db, session: str) -> dict | None:
    """The session's newest run, whatever narrated its first beats."""
    return narration.newest_run(db, session)


def session_cover(db, session: str) -> dict | None:
    """The session in one read: coarse for what is old, and expanded all the way down to raw at the
    newest end.

    **The rule, in one line: take the blocks with nothing above them, then open the newest one, and
    keep opening the newest, down to the exchanges themselves.**

    The blocks with nothing above them — the pyramid's top edge — tile the session exactly once, so
    they are the whole session and nothing twice. But they are coarse, and the coarsest of them is
    the newest: at the batch pace this session's top edge is TWO blocks of 1024, the second a single
    paragraph over 572 exchanges. Handed that, a model writes the arc ("moved from X to Y") because
    an arc is all it can see. Opening the newest block, and the newest of its children, and so on,
    gives the same total coverage with the present in full detail — which is what a session summary
    is a statement about.

    On a long session (e.g. 1,595 beats), the top edge alone is only 2 coarse blocks and reads as a
    high-level arc; opened down the newest branch, it becomes one block of 1024, two of 256, three of
    16, two of 4 and the last raw exchanges — the same span, with the recent end legible.

    No token budget and no weighting dial. The shape is whatever the distiller has built, opened at
    the end where the work is.

    Returns {"blocks", "text", "newest", "rank", "run_id"} or None when there is nothing yet."""
    run = _latest_run(db, session)
    if not run:
        return None
    # the run's tiles, live on a table bucket: a tile narrate wrote a moment ago is read now
    rows = narration.tiles_of_run(db, session, run["run_id"])
    # One narration beat per position, whatever made it.
    beats = narration.beats_over(db, session, 0, 2**31 - 1)
    if not rows and not beats:
        return None
    if not rows:                                    # a run under four exchanges IS its beats
        beats.sort(key=lambda b: b["seq"])
        return {"blocks": len(beats), "text": "\n\n".join(b["text"] for b in beats),
                "newest": _beat_ref(db, beats[-1]), "rank": 0, "run_id": run["run_id"]}

    by_pos = {(r["rank"], r["seq"]): r for r in rows}
    beat_by_seq = {b["seq"]: b for b in beats}

    # The top edge: every block the coarser block above it does not exist for.
    edge = [r for r in rows if (r["rank"] * 4, r["seq"] // 4) not in by_pos]
    edge.sort(key=lambda r: r["lo"])

    out = edge[:-1]                                 # everything but the newest stays coarse
    node = edge[-1]
    while node["rank"] > 0:                         # open the newest, and keep opening the newest
        kids = [by_pos[(node["rank"] // 4, node["seq"] * 4 + j)]
                for j in range(4) if (node["rank"] // 4, node["seq"] * 4 + j) in by_pos] \
            if node["rank"] > 4 else []
        if node["rank"] == 4:                       # a block of four opens into raw exchanges
            raw = [beat_by_seq[i] for i in range(node["lo"], node["hi"] + 1) if i in beat_by_seq]
            out += [{"id": _beat_ref(db, b), "rank": 0, "lo": b["seq"], "hi": b["seq"],
                     "text": b["text"]} for b in raw]
            node = None
            break
        if not kids:                                # nothing below it was built; it stands as it is
            out.append(node)
            node = None
            break
        out += kids[:-1]
        node = kids[-1]
    if node is not None:
        out.append(node)

    out.sort(key=lambda r: r["lo"])
    return {"blocks": len(out), "text": "\n\n".join(r["text"] for r in out),
            "newest": out[-1]["id"], "rank": out[-1]["rank"], "run_id": run["run_id"]}


def top_tile(db, session: str) -> dict | None:
    """The session's HIGHEST COMPLETE tile: the coarsest rank whose span the run has filled, and the
    newest tile at that rank — position (R, n//R - 1), whose id follows from the run and the position,
    so this reads ONE row and never scans the run's tiles.

    Ranks are tried coarsest first and the first one with a row wins, so a run that is still building
    its top rank is summarized from the coarsest tile that EXISTS. With no tile at all (a run under
    four beats) it falls back to the first beat, as before. Returns {"id", "rank", "text", "run_id"}."""
    run = _latest_run(db, session)
    if not run:
        return None
    n = narration.extent(db, session)["positions"]
    for rank in sorted((r for r in dofm.ranks_for(n) if r > 0), reverse=True):
        seq = n // rank - 1                                # the newest tile whose span is full
        hit = narration.tile_at(db, run["run_id"], rank, seq)
        if hit:
            return {"id": hit["id"], "rank": rank, "text": hit["text"], "run_id": run["run_id"]}
    first = narration.beat_at(db, session, 0)
    if not first:
        return None
    return {"id": _beat_ref(db, first), "rank": 0, "text": first["text"], "run_id": run["run_id"]}


def _ask(titler: "narrate.Llm", text: str) -> tuple[str, str]:
    out = titler.call(f"Session summary:\n\n{text.strip()[:6000]}")
    m = re.search(r"\{.*\}", out, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
        title = " ".join(str(d.get("title", "")).split()).strip(" .\"'")
        sentence = " ".join(str(d.get("sentence", "")).split()).strip()
    except Exception:
        title, sentence = "", ""
    if not sentence:   # fall back to the tile's own first sentence
        sentence = re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0][:240]
    if not title or re.match(r"(?i)^(the )?(session|user|assistant)\b", title):
        title = ""
    if not title:   # last resort: the sentence's first clause, minus a leading 'The session/user/assistant ...'
        core = re.sub(r"(?i)^(the )?(session|user|assistant)\s+\w+\s+", "", sentence)
        title = " ".join(core.split()[:6]).strip(" .,;:")
    return title[:80], sentence[:300]


def current(db, session: str) -> dict | None:
    """The session's own `session_summary` row — ONE row, not the table."""
    if "session_summary" not in store.table_names(db):
        return None
    rows = (db.open_table("session_summary").search().where(f"session = '{session}'")
            .limit(1).to_arrow().to_pylist())
    return rows[0] if rows else None


def text_hash(text: str) -> str:
    """Hash of the cover text a title was made from: a block redone under the same id changes
    this hash, not the id."""
    return hashlib.sha256((text or "").encode()).hexdigest()[:16]


def last_moved(db, session: str) -> str | None:
    """The conversation's newest message clock, from its record (`session_stats.last_ts`): one row."""
    if "session_stats" not in store.table_names(db):
        return None
    rows = (db.open_table("session_stats").search().where(f"session = {narrate._q(session)}")
            .select(["last_ts"]).limit(1).to_arrow().to_pylist())
    return rows[0]["last_ts"] if rows else None


def stale(cur: dict | None, top: dict, moved: str | None) -> str | None:
    """Why the title is out of date, or None when it is not: the title records the newest block of the
    cover it was made from AND a hash of the text, and is made again when either changes.

    A title created before hashes were recorded has none. It counts as current, and records the hash of the
    text now, unless its conversation moved after both the title was made and the incremental-growth cutoff
    (`narrate.A_LIVE`) -- then a block under it may have been redone under the same id, and it is made again, once."""
    if not cur:
        return "no title yet"
    if cur.get("top_tile_id") != top["newest"]:
        return f"the newest block moved {cur.get('top_tile_id')} -> {top['newest']}"
    have = cur.get("top_text_hash")
    if have:
        return None if have == text_hash(top["text"]) else f"the text under {top['newest']} changed (same block id)"
    t_moved, t_made, t_live = narrate.when(moved), narrate.when(cur.get("created")), narrate.when(narrate.A_LIVE)
    if t_moved and t_made and t_live and t_moved > max(t_made, t_live):
        return "made before titles recorded their text, and the conversation moved since the cause was stopped"
    return None


def _ensure_hash_column(db) -> None:
    """Ensure `session_summary` has `top_text_hash`, initially null, once. Two title jobs at once may both try;
    the one that loses finds it already present."""
    if "session_summary" not in store.table_names(db):
        return
    t = db.open_table("session_summary")
    if "top_text_hash" in t.schema.names:
        return
    try:
        t.add_columns({"top_text_hash": "CAST(NULL AS STRING)"})
        print("summarize: session_summary gained top_text_hash (F18 B4), all null")
    except Exception as e:
        if "top_text_hash" not in db.open_table("session_summary").schema.names:
            raise SystemExit(f"summarize: could not add top_text_hash to session_summary: {e}")


def summarize(db, session: str, force: bool = False) -> dict | None:
    """Lazy: regenerate only when the highest complete tile changed (or --force). Returns the row, or
    None if the session has nothing to summarize yet."""
    top = session_cover(db, session)
    if not top:
        print(f"summarize: {session} — no run with anything in it yet; nothing to do (no model call)")
        return None
    _ensure_hash_column(db)
    cur = current(db, session)
    # The lazy check avoids calling the model when nothing has changed. It watches both the NEWEST
    # block of the cover (rather than the biggest finished one, so it fires when the session grows
    # instead of once per 1,024 exchanges) and the hash of the text it was made from, so a block
    # redone under the same id is detected.
    why = stale(cur, top, last_moved(db, session))
    if cur and not force and why is None:
        if not cur.get("top_text_hash"):
            row = {**cur, "top_text_hash": text_hash(top["text"])}
            store.upsert_rows(db, "session_summary", SessionSummary, [row], key="session")
            print(f"summarize: {session} — nothing new since {top['newest']}; recorded the hash of the text it "
                  f"stands on (no model call, one row merged)")
            return row
        print(f"summarize: {session} — nothing new since {top['newest']}; "
              f"nothing to do (no model call, no write)")
        return cur
    titler = narrate.llm(TASK_TYPE)
    titler.record(db)                               # its provenance record, written on first use
    title, sentence = _ask(titler, top["text"])
    # Conversations are titled once: a conversation that already has a title keeps it, and this job
    # (including stale-title refreshes) updates only the summary line under it in a single model call.
    kept = (cur or {}).get("title") or ""
    if kept:
        title = kept
    row = {"session": session, "run_id": top["run_id"], "title": title, "sentence": sentence,
           "top_tile_id": top["newest"], "top_rank": int(top["rank"]), "model": titler.model,
           "created": datetime.now(timezone.utc).isoformat(), "top_text_hash": text_hash(top["text"])}
    store.upsert_rows(db, "session_summary", SessionSummary, [row], key="session")
    was = (cur or {}).get("top_tile_id", "(none)")
    print(f"summarize: {session} — {why or 'forced'} (was {was}); read {top['blocks']} "
          f"blocks covering the whole session; {'summary line refreshed, title kept' if kept else 'titled'} "
          f"(one model call), one row merged")
    return row


def main() -> None:
    argv = sys.argv[1:]
    db = store.connect()
    if argv and argv[0] == "--all":
        runs = db.open_table("digest_run").search().select(["session"]).limit(100000).to_arrow().to_pylist()
        sessions = sorted({r["session"] for r in runs})
        n = 0
        for s in sessions:
            before = (current(db, s) or {}).get("top_tile_id")
            row = summarize(db, s, force="--force" in argv)
            if row and row.get("top_tile_id") != before:
                n += 1
                print(f"  {row['title']}  —  {row['sentence'][:90]}")
        print(f"summarize: {len(sessions)} sessions, {n} (re)generated")
    elif argv:
        try:
            row = summarize(db, argv[0], force="--force" in argv)
        except narrate.CallCapReached as e:
            print(f"summarize: STOPPED AT THE CAP — {e}; nothing written", flush=True)
            print(narrate.call_report(), flush=True)
            sys.exit(3)
        print(narrate.call_report(), flush=True)
        if row:
            print(json.dumps(row, indent=1))
        else:
            print("(nothing to summarize yet)")
    else:
        raise SystemExit("usage: summarize.py --all [--force] | <session> [--force]")


if __name__ == "__main__":
    main()
