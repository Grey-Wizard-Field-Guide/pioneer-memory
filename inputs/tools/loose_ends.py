"""loose_ends.py — the store finds its loose ends; the Hot Buffer puts them right.

    python loose_ends.py hour  --base URL --state DIR [--find-only]     # the conversations that changed this hour
    python loose_ends.py night --state DIR [--base URL] [--find-only]   # every conversation, in a rotation
    python loose_ends.py check <session> [--find-only]                  # one conversation, printed

**The rule:** the Hot Buffer gathers loose ends and puts each in the right place; the store's job
is to find them, on its own schedule — every hour over the conversations that changed, every night over all of them.
No side mechanism, no delete-and-rebuild, no scan that reads the whole store at once.

Four checks, each from data the store already keeps, one conversation at a time:

  grown beat      a beat whose exchange now runs past the span it was narrated from, with something narration
                  narrates in between. Every hour this runs inside the narration itself; at night every beat
                  of every conversation is compared with where its exchange ends now (the user-turn boundaries,
                  `narrate._session_bounds`, and the rows in the gap only).
  not narrated    the conversation's record (`session_stats.narratable_last`, kept by the save with the same rule
                  as `narrate._render`) past where narration reached (its last beat's last row).
  never read      the reader's own receipt check: a live block of the run whose node carries no receipt.
  stale title     the title's newest block or the hash of the text it was made from, against the cover now.

What they find becomes the queue's usual work: a narration (grown beat, not narrated), a title (stale title),
or the next hourly read (never read). The narration writes through the Hot Buffer like any other. One exception:
a beat that grew only before the incremental-growth cutoff (`narrate.A_LIVE`) is an older short beat; it is
found and shown, and narrated again only when `DT_RENARRATE_OLD=yes` is set.

**What is kept** (files, one record each, under `<state>/loose_ends/`, shown by the store service at `/loose-ends`):

  runs/<stamp>-<hour|night>.json   each run: when, how long, what it checked, what it found and did
  open.json                        what is found and not yet cleared: since when, what was done, and why it has
                                   not cleared (held for the person's decision, or the job asked for did not put it right)
  rotation.json                    where the night's rotation is: a rotation stopped part-way resumes there
  hour.json                        when the hourly check last ran: "changed" is since then
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import hot_buffer as hb
import narrate
import narration
import store

HERE = pathlib.Path(__file__).resolve().parent

GROWN, NOT_NARRATED, UNREAD, STALE_TITLE = "grown beat", "not narrated", "never read", "stale title"
#: What a found loose end is put right by.
FIX = {GROWN: "narrate", NOT_NARRATED: "narrate", STALE_TITLE: "title", UNREAD: "read", "check failed": "none"}
HELD = ("grew before the cause was stopped (12 Oct 21:57): one of the old short beats, narrated again when "
        "DT_RENARRATE_OLD=yes is set")
HELD_TITLE = ("made before the cause was stopped and its conversation has not moved since: out of date by a rule "
              "changed after it, remade when DT_RENARRATE_OLD=yes is set")
#: How often the night's rotation writes where it is.
SAVE_EVERY = 20


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def say(msg: str) -> None:
    print(f"{now()} loose_ends: {msg}", flush=True)


# ---- the service: the queue's door, and the record's count --------------------------------------------------------
class Service:
    def __init__(self, base: str | None):
        self.base = (base or "").rstrip("/")
        self._settings_cache: dict | None = None
        self._builder_node_miner_ok: bool | None = None

    def call(self, path: str, method: str = "GET", body: dict | None = None, timeout: int = 120):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f"{self.base}{path}", data=data, method=method,
                                     headers={"content-type": "application/json"} if data else {})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
        return json.loads(raw) if raw else {}

    def stage_configured(self, stage: str) -> bool:
        """Whether the models needed by `stage` are configured/available on this store."""
        if not self.base or stage not in ("narrate", "title", "read"):
            return True
        if self._settings_cache is None:
            try:
                raw = self.call("/settings", timeout=10)
                self._settings_cache = raw.get("settings") if isinstance(raw, dict) else {}
            except Exception:
                self._settings_cache = {}
        entries = self._settings_cache
        if not isinstance(entries, dict) or not entries:
            return True

        def is_set(key: str) -> bool:
            entry = entries.get(key)
            return isinstance(entry, dict) and isinstance(entry.get("value"), dict)

        if stage == "narrate":
            return is_set("models.narrator") and is_set("models.summarizer")
        if stage == "title":
            return is_set("models.titler")
        if stage == "read":
            if not is_set("models.embedder"):
                return False
            if is_set("models.node_miner"):
                return True
            if self._builder_node_miner_ok is None:
                url = (os.environ.get("DT_MEMORY_BUILDER") or "http://127.0.0.1:8702").rstrip("/")
                try:
                    with urllib.request.urlopen(f"{url}/health", timeout=5) as r:
                        nm = (json.loads(r.read()).get("models") or {}).get("node_miner") or {}
                    self._builder_node_miner_ok = nm.get("state") in ("local model", "connected")
                except Exception:
                    self._builder_node_miner_ok = False
            return self._builder_node_miner_ok
        return True

    def ask(self, stage: str, session: str) -> dict:
        """Queue the usual job for a loose end: {"state", "job"} or {"state", "reason"}."""
        try:
            got = self.call("/queue/enqueue", "POST", {"stage": stage, "session": session, "loose_end": True})
        except urllib.error.HTTPError as e:
            try:
                why = json.loads(e.read()).get("message") or str(e)
            except Exception:
                why = str(e)
            return {"state": "refused", "reason": why}
        if got.get("pending"):
            return {"state": "queued", "reason": f"a {stage} was already waiting; it is marked as asked by the check"}
        return {"state": "queued", "job": got.get("id", "")}

    def job(self, job_id: str) -> dict:
        try:
            return self.call(f"/jobs/{job_id}")
        except Exception:
            return {}

    def jobs_since(self, stage: str, since: str) -> list[dict]:
        """The stage's jobs started since `since` (and a margin before it, for a long one that finished since),
        newest first, a page of 500 at a time."""
        floor = narrate.when(since) - timedelta(hours=6)
        out, offset = [], 0
        while True:
            page = self.call(f"/jobs?stage={stage}&limit=500&offset={offset}").get("jobs", [])
            out.extend(page)
            if len(page) < 500 or any((narrate.when(j.get("started")) or floor) < floor for j in page):
                return out
            offset += 500


# ---- the records ----------------------------------------------------------------------------------------------
def records(db) -> dict[str, dict]:
    """Every conversation's record (`session_stats`): the store's own table of them, a row each."""
    t = db.open_table("session_stats")
    have = set(t.schema.names)
    cols = [c for c in ("session", "source", "title", "is_subagent", "messages", "first_ts", "last_ts", "kind",
                        "parent", "turns", "replies", "narratable", "narratable_last") if c in have]
    return {r["session"]: r for r in t.search().select(cols).limit(10_000_000).to_list()}


def conversations(db, recs: dict[str, dict]) -> list[str]:
    """The conversations the rules say to distil (`policy.py`, decisions.toml): the only ones with loose ends."""
    import policy
    classes = policy.load()
    rows = policy.with_turns(db, [dict(r) for r in recs.values()])
    return sorted(r["session"] for r in rows if policy.classify(r, classes)["verdict"] == "distil")


def counts(db, svc: Service, recs: dict[str, dict], sessions: list[str], tools: bool, find_only: bool,
           timing: dict) -> None:
    """Backfill narratable counts in place for records missing them. The store service counts and
    keeps them (`POST /sessions/narratable`, from those conversations' own rows) — the record's upkeep, done in a
    find-only run too; with no service, or one that cannot, they are counted here and nothing is kept."""
    lacking = [s for s in sessions if recs.get(s, {}).get("narratable") is None
               or recs.get(s, {}).get("narratable_last") is None]
    if not lacking:
        return
    t0 = time.time()
    kept = 0
    if svc.base:
        for c in range(0, len(lacking), 25):
            try:
                got = svc.call("/sessions/narratable", "POST", {"sessions": lacking[c:c + 25]}, timeout=1800)
            except Exception as e:
                say(f"the service could not count the records ({e}); counting here, keeping nothing")
                break
            kept += got.get("filled", 0)
            for r in got.get("records", []):
                recs.setdefault(r["session"], {}).update(narratable=r["narratable"], narratable_last=r["narratable_last"])
    for s in lacking:
        if recs.get(s, {}).get("narratable") is None or recs.get(s, {}).get("narratable_last") is None:
            n, last = narrate.count_narratable(db, s, tools)
            recs.setdefault(s, {}).update(narratable=n, narratable_last=last)
    timing["counts_s"] = timing.get("counts_s", 0) + round(time.time() - t0, 2)
    timing["counted"] = timing.get("counted", 0) + len(lacking)
    timing["counts_kept"] = timing.get("counts_kept", 0) + kept


# ---- one conversation -----------------------------------------------------------------------------------------
def check(db, session: str, rec: dict, *, night: bool, tools: bool, timing: dict) -> list[dict]:
    """The four checks over one conversation; each finding {session, kind, detail, old?}. Reads its run, its live
    blocks, (at night) its user-turn boundaries and the rows in its gaps, its title and its record."""
    import reader
    import title_generator as tg
    out: list[dict] = []

    def tick(part: str, t0: float) -> None:
        timing[part] = round(timing.get(part, 0) + time.time() - t0, 3)

    t0 = time.time()
    run = narration.newest_run(db, session)
    run_id = run["run_id"] if run else None
    resilient = os.environ.get("DT_FLAG_MEM_RESILIENCE", "").strip().lower() in ("1", "true", "yes", "on")
    beats = {b.block.seq: b.block for b in hb.live_blocks(session=session, beats=True, tiles=False, include_placed=resilient)
             if isinstance(b.block, hb.BeatRecord)}
    tick("blocks_s", t0)
    spans = {i: (b.first_seq, b.last_seq) for i, b in beats.items()}
    narrated_to = max((b.last_seq for b in beats.values()), default=-1)

    # Grown beat — every beat against where its exchange ends now (at night; hourly checks run during narration)
    if night and spans:
        t0 = time.time()
        for g in narrate.grown(db, session, spans, narrate._session_bounds(db, session, beat_spans=spans), tools):
            out.append({"session": session, "kind": GROWN, "old": g["old"],
                        "detail": f"beat {g['beat']} narrated to raw row {g['was']}; its exchange now runs to "
                                  f"{g['now']} ({g['rows']} narratable row(s) in between, newest {g['newest']})"})
        tick("b1_s", t0)

    # Not narrated — the record past where narration reached; the gap read only when the record says there is one
    t0 = time.time()
    last = rec.get("narratable_last")
    if last is not None and last > narrated_to:
        gap = narrate.tail(db, session, narrated_to, tools)
        # with no beat yet, rows before any user turn begin no exchange: narration has nothing to narrate there
        if gap["rows"] and (beats or gap["starts"]):
            # rows with no new user turn are the last exchange growing: an old one is one of the short beats
            old = (not gap["starts"]) and narrate.is_old(gap["newest"]) and bool(beats)
            where = f"after raw row {narrated_to}" if beats else "never narrated"
            out.append({"session": session, "kind": NOT_NARRATED, "old": old,
                        "detail": f"{gap['rows']} narratable message(s) {where} (rows {gap['first']}-{gap['last']}"
                                  f"{', a new exchange among them' if gap['starts'] else ', the last exchange growing'})"})
    tick("b2_s", t0)

    # Never read — the reader's own receipt check, over the run's live objects
    if run_id:
        t0 = time.time()
        objs = reader.live_run_objects(db, run_id, session)
        unread = [o for o in objs if o["id"] not in reader.live_already_read(session, run_id, objs)]
        if unread:
            out.append({"session": session, "kind": UNREAD,
                        "detail": f"{len(unread)} of {len(objs)} narrated piece(s) of {run_id} carry no read receipt"})
        tick("b3_s", t0)

    # Stale title — the title against the cover it should stand on
    if run_id:
        t0 = time.time()
        top = tg.session_cover(db, session)
        if top:
            cur = tg.current(db, session)
            why = tg.stale(cur, top, rec.get("last_ts"))
            if why:
                # A title made before the incremental-growth cutoff whose conversation has not moved since it was made
                # is out of date only due to older rules: historical state, remade only when DT_RENARRATE_OLD=yes is
                # set, like older short beats, rather than re-queued automatically each night.
                made, moved = narrate.when((cur or {}).get("created")), narrate.when(rec.get("last_ts"))
                old = bool(cur) and made is not None and narrate.is_old(cur.get("created")) and \
                    (moved is None or moved <= made)
                out.append({"session": session, "kind": STALE_TITLE, "detail": why, "old": old,
                            **({"why_held": HELD_TITLE} if old else {})})
        tick("b4_s", t0)
    return out


# ---- what is found becomes normal work; what does not clear says why --------------------------------------------
def act(svc: Service, findings: list[dict], find_only: bool, defer_reads: bool) -> None:
    """Each finding gets its usual job, once per conversation and stage: a narration, a title, or (for unread blocks)
    the next hourly read. A held finding gets nothing. Sets `action`, `state` and `job` (or `reason`)."""
    asked: dict[tuple[str, str], dict] = {}
    for f in findings:
        stage = FIX[f["kind"]]
        f["action"] = stage
        if f.get("old") and not narrate.renarrate_old():
            f["state"], f["reason"] = "held", f.get("why_held", HELD)
            continue
        if stage == "none":
            f["state"], f["reason"] = "not checked", "the check itself failed; see the detail"
            continue
        if find_only:
            f["state"] = "found"
            continue
        if stage == "read" and defer_reads:
            if not svc.stage_configured("read"):
                f["state"], f["reason"] = "skipped", "models.node_miner is not connected"
                continue
            f["state"], f["reason"] = "queued", "the next hourly read"
            continue
        if not svc.stage_configured(stage):
            f["state"], f["reason"] = "skipped", f"model for {stage} is not connected"
            continue
        key = (stage, f["session"])
        if key not in asked:
            asked[key] = svc.ask(stage, f["session"])
        f.update(asked[key])


def ledger(state: pathlib.Path, svc: Service, checked: list[str], findings: list[dict], at: str) -> dict:
    """`open.json`: what is found and not yet cleared. A finding seen again after the job asked for it finished is
    not clearing, with that job's own outcome as the reason; one not seen again in a conversation checked now is
    cleared and leaves the list."""
    path = state / "loose_ends" / "open.json"
    try:
        book = json.loads(path.read_text())
    except Exception:
        book = {}
    seen = {f"{f['session']}|{f['kind']}" for f in findings}
    cleared = []
    for key in list(book):
        if book[key]["session"] in checked and key not in seen:
            cleared.append(book.pop(key))
    for f in findings:
        key = f"{f['session']}|{f['kind']}"
        e = book.get(key)
        if e is None:
            e = book[key] = {"session": f["session"], "kind": f["kind"], "first_found": at, "times": 0}
        else:
            prev = e.get("job")
            if prev and e.get("state") in ("queued", "not clearing"):
                j = svc.job(prev) if svc.base else {}
                if j.get("status") in ("done", "failed", "cancelled"):
                    f["state"] = "not clearing"
                    f["reason"] = f"{prev} ended {j['status']}: {j.get('detail') or 'no detail'}; found again"
        e.update(detail=f["detail"], last_found=at, times=e["times"] + 1, action=f.get("action"),
                 state=f.get("state"), reason=f.get("reason", ""), job=f.get("job") or e.get("job", ""))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(book, indent=1))
    tmp.replace(path)
    return {"open": len(book), "cleared": len(cleared)}


def write_run(state: pathlib.Path, rec: dict) -> pathlib.Path:
    d = state / "loose_ends" / "runs"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{rec['id']}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(path)
    return path


def waiting_reads(state: pathlib.Path) -> list[str]:
    """The conversations a check found unread and left for the hourly read: the cycle reads them with its own."""
    try:
        book = json.loads((state / "loose_ends" / "open.json").read_text())
    except Exception:
        return []
    return sorted({e["session"] for e in book.values() if e["kind"] == UNREAD and e.get("state") != "held"})


# ---- the hour and the night -------------------------------------------------------------------------------------
def _tools() -> bool:
    return narrate.llm("narrator").view == "signal"


def changed_since(svc: Service, recs: dict[str, dict], since: str) -> list[str]:
    """The conversations that changed since `since`: a narration or title asked or finished for them, or their
    record's newest message after it."""
    out = set()
    t_since = narrate.when(since)
    for stage in ("narrate", "title"):
        for j in svc.jobs_since(stage, since):
            t = max((x for x in (narrate.when(j.get("started")), narrate.when(j.get("finished"))) if x), default=None)
            if j.get("session") and t and t >= t_since:
                out.add(j["session"])
    for s, r in recs.items():
        t = narrate.when(r.get("last_ts"))
        if t and t_since and t >= t_since:
            out.add(s)
    return sorted(out)


def hour(db, svc: Service, state: pathlib.Path, find_only: bool = False) -> dict:
    """The hourly check, after the hour's narration and titles (cycle.py): checks not-narrated, unread,
    and stale-title findings over conversations that changed since the last run (grown beats are handled
    directly during narration). Returns the run record; its unread conversations are read by this hour's read."""
    t_start, started = time.time(), now()
    mark = state / "loose_ends" / "hour.json"
    try:
        since = json.loads(mark.read_text())["at"]
    except Exception:
        since = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(timespec="seconds")
    recs = records(db)
    want = set(conversations(db, recs))
    todo = [s for s in changed_since(svc, recs, since) if s in want]
    tools, timing = _tools(), {}
    counts(db, svc, recs, todo, tools, find_only, timing)
    findings: list[dict] = []
    for s in todo:
        findings.extend(check(db, s, recs.get(s, {}), night=False, tools=tools, timing=timing))
    act(svc, findings, find_only, defer_reads=True)
    rec = {"id": f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-hour", "kind": "hour", "started": started,
           "finished": now(), "seconds": round(time.time() - t_start, 1), "since": since, "checked": len(todo),
           "find_only": find_only, "timing": timing, "findings": findings}
    rec["ledger"] = ledger(state, svc, todo, findings, started)
    write_run(state, rec)
    if not find_only:
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.write_text(json.dumps({"at": started}))
    say(f"hour: {len(todo)} changed conversation(s) checked in {rec['seconds']}s; {len(findings)} loose end(s)")
    return rec


def night(db, svc: Service, state: pathlib.Path, find_only: bool = False, limit: int | None = None) -> dict:
    """The night's rotation: every conversation, one at a time, all four checks. Where it is is written every
    `SAVE_EVERY` conversations, so a rotation stopped part-way (a restart, a kill) resumes there next time."""
    rot_path = state / "loose_ends" / "rotation.json"
    rot_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        rot = json.loads(rot_path.read_text())
    except Exception:
        rot = {}
    recs = records(db)
    order = conversations(db, recs)
    if rot.get("finished") or not rot.get("id") or rot.get("find_only") != find_only:
        rot = {"id": f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-night", "started": now(), "after": "",
               "done": 0, "total": len(order), "seconds": 0.0, "finished": None, "find_only": find_only}
        say(f"night: a new rotation over {len(order)} conversation(s)")
    else:
        say(f"night: resuming rotation {rot['id']} after {rot['after']!r} ({rot['done']} of {rot['total']} done)")
    run_path = state / "loose_ends" / "runs" / f"{rot['id']}.json"
    try:
        run = json.loads(run_path.read_text())
    except Exception:
        run = {"id": rot["id"], "kind": "night", "started": rot["started"], "findings": [], "timing": {},
               "checked": 0, "find_only": find_only}
    todo = [s for s in order if s > rot["after"]]
    if limit:
        todo = todo[:limit]
    tools, timing = _tools(), run["timing"]
    batch: list[str] = []
    found: list[dict] = []
    t_seg = time.time()

    def save(final: bool) -> None:
        nonlocal t_seg, batch, found
        act(svc, found, find_only, defer_reads=True)
        run["findings"].extend(found)
        run["ledger"] = ledger(state, svc, batch, found, run["started"])
        rot["seconds"] = round(rot["seconds"] + time.time() - t_seg, 1)
        t_seg = time.time()
        rot["done"] += len(batch)
        if batch:
            rot["after"] = batch[-1]
        run["checked"] = rot["done"]
        run["total"] = rot["total"]
        run["seconds"] = rot["seconds"]
        if final and rot["done"] >= rot["total"]:
            rot["finished"] = run["finished"] = now()
        write_run(state, run)
        rot_path.write_text(json.dumps(rot, indent=1))
        batch, found = [], []

    for n, s in enumerate(todo, 1):
        counts(db, svc, recs, [s], tools, find_only, timing)
        try:
            found.extend(check(db, s, recs.get(s, {}), night=True, tools=tools, timing=timing))
        except Exception as e:
            found.append({"session": s, "kind": "check failed", "detail": f"{type(e).__name__}: {e}"[:300]})
        batch.append(s)
        if n % SAVE_EVERY == 0:
            save(False)
            say(f"night: {rot['done']} of {rot['total']} in {rot['seconds']}s; {len(run['findings'])} found so far")
    save(True)
    say(f"night: {rot['done']} of {rot['total']} conversation(s) in {rot['seconds']}s"
        f"{' — rotation finished' if rot['finished'] else ''}; {len(run['findings'])} loose end(s)")
    return run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["hour", "night", "check"])
    ap.add_argument("session", nargs="?")
    ap.add_argument("--base", default=os.environ.get("DT_STORE_SERVICE", ""))
    ap.add_argument("--state", default=os.environ.get("STATE_DIR", "state"))
    ap.add_argument("--find-only", action="store_true", help="find and record; queue nothing")
    ap.add_argument("--limit", type=int, help="night: at most this many conversations this time")
    a = ap.parse_args()
    state = pathlib.Path(a.state)
    if not state.is_absolute():
        state = (HERE / ".." / ".." / state).resolve()
    db = store.connect()
    svc = Service(a.base)
    if a.what == "check":
        recs = records(db)
        tools, timing = _tools(), {}
        counts(db, svc, recs, [a.session], tools, True, timing)
        print(json.dumps({"findings": check(db, a.session, recs.get(a.session, {}), night=True, tools=tools,
                                            timing=timing), "timing": timing}, indent=1))
    elif a.what == "hour":
        hour(db, svc, state, a.find_only)
    else:
        night(db, svc, state, a.find_only, a.limit)


if __name__ == "__main__":
    main()
