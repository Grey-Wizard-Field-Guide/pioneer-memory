"""cycle.py — one batch pass of the whole pipeline, on the hour.

    uv run --with lancedb --with boto3 python cycle.py --base http://127.0.0.1:8701

**Why a cycle and not a live pipeline.** Realtime costs the store fifteen process starts and a model
load for every message you send, and the housekeeping it triggers is still draining when the next
message arrives. Until that is worth solving properly, the work is batched: nothing processes between
cycles, and once an hour everything outstanding goes through intake -> narrate -> summarize -> read in
one pass, followed by one upkeep. The largest possible batch is the cheapest per message — above all
for the read, which loads GLiNER2 once for the whole batch (`reader.py read-many`) instead of once per
session.

**Maintenance is not here.** The store's upkeep is its own system on its own timer (`upkeep.py`),
and neither waits for the other. They cannot collide: the queue refuses to start upkeep of a table
while a job that writes that table is running, which is the guarantee both of them lean on instead of
coordinating.

**The stages stay paused between cycles.** This driver is what un-pauses them, one at a time, in
pipeline order, and pauses them again when that stage has drained. That is what makes it a batch
rather than a queue that happens to be busy — and it is also what makes the per-stage timing in the
diagnostic mean something, because only one stage is ever running.

**One cycle at a time.** The lock is the whole of the "if it is still running at the top of the hour,
we wait" rule: a second cycle finds the lock held, says so, and exits 0. It is not an error for a
cycle to take more than an hour; the first catch-up runs are expected to.

**The diagnostic** is the point of the exercise as much as the work is. Every phase records its wall
time, how many jobs it ran, and how many new versions each table gained — a version is one commit, so
that is the honest count of what the phase asked the store to do. It lands in
`<state>/cycles/<timestamp>.json` and is printed as a table at the end.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone

import store

HERE = pathlib.Path(__file__).resolve().parent

#: The stages this driver drives, in pipeline order. `read` is not here: the batch reads through
#: `read_batch`, one process for the whole list.
WORK = ["intake", "narrate", "title"]

#: Tables worth compacting, and the ones that carry indexes. Both are read from the store, not
#: guessed; these are only the order they are visited in.
POLL_S = 5
#: A slow service is asked again, never abandoned; only this long with no answer at all stops a cycle.
NO_ANSWER_S = 600
#: A background queuing that says it is still working after this long is stuck, not slow.
NO_PROGRESS_S = 1800


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def say(msg: str) -> None:
    print(f"{now()} {msg}", flush=True)


class Service:
    """The queue, over HTTP. Nothing here reaches into the store the service owns."""

    def __init__(self, base: str):
        self.base = base.rstrip("/")

    def _call(self, path: str, method: str = "GET", body: dict | None = None, timeout: int = 30):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f"{self.base}{path}", data=data, method=method,
                                     headers={"content-type": "application/json"} if data else {})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
        return json.loads(raw) if raw else {}

    def queue(self) -> dict:
        return {s["stage"]: s for s in self._call("/queue")["stages"]}

    def settings(self) -> dict:
        try:
            return self._call("/settings")
        except Exception:
            return {}

    def health(self) -> dict:
        try:
            return self._call("/health")
        except Exception:
            return {}

    def pause(self, stage: str) -> None:
        self._call(f"/queue/{stage}/pause", "POST")

    def resume(self, stage: str) -> None:
        self._call(f"/queue/{stage}/resume", "POST")

    def enqueue(self, stage: str, **kw) -> dict:
        return self._call("/queue/enqueue", "POST", {"stage": stage, **kw})

    def jobs(self, stage: str, status: str, limit: int = 2000) -> list[dict]:
        out = self._call(f"/jobs?stage={stage}&status={status}&limit={limit}")
        return out.get("jobs", out if isinstance(out, list) else [])

    def log(self, job_id: str) -> str:
        req = urllib.request.Request(f"{self.base}/jobs/{job_id}/log")
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read().decode("utf-8", "replace")

    def status(self, stage: str) -> dict | None:
        """The stage's status, asked again when the service is slow to answer: a slow answer is not a
        failure. Gives up only after `NO_ANSWER_S` without any answer."""
        t0 = time.time()
        while True:
            try:
                return self.queue().get(stage)
            except (TimeoutError, urllib.error.URLError) as e:
                if time.time() - t0 > NO_ANSWER_S:
                    raise SystemExit(f"the service has not answered for {NO_ANSWER_S}s ({e}); stopping")
                say(f"the service is slow to answer ({e}); asking again")
                time.sleep(POLL_S)

    def queue_all(self, stage: str) -> dict:
        """Ask the service to queue `stage` for every waiting session, then CHECK its progress until it
        says it is done. Never a request held open and killed on a timer: stops only on
        an error the service reports, or when it has said it is working for `NO_PROGRESS_S` with no end."""
        try:
            self.enqueue(stage)
        except urllib.error.HTTPError as e:
            if e.code != 409:                       # 409: one is already working; wait for it below
                raise
        t0 = time.time()
        while True:
            q = (self.status(stage) or {}).get("queuing") or {}
            if not q.get("active"):
                if q.get("error"):
                    raise SystemExit(f"{stage}: the service could not queue: {q['error']}")
                say(f"{stage}: queued {q.get('queued', 0)}, {q.get('skipped', 0)} already waiting, "
                    f"in {int(time.time() - t0)}s")
                return q
            if time.time() - t0 > NO_PROGRESS_S:
                raise SystemExit(f"{stage}: the service has been queuing for {NO_PROGRESS_S}s without finishing; stopping")
            time.sleep(POLL_S)

    def drain(self, stage: str, quiet_for: int = 2) -> int:
        """Wait until the stage has nothing pending and nothing running, and stays that way. Returns
        how many seconds it took. A stage the service does not know is not waited for. Stops early
        instead of hanging forever if the Memory Builder reports the stage waiting on an unconfigured
        model or makes no progress for NO_PROGRESS_S."""
        t0 = time.time()
        last_change = t0
        last_counts: tuple[int, int] | None = None
        quiet = 0
        match_stages = {stage, "read"} if stage == "read_batch" else {stage}
        while True:
            s = self.status(stage)
            if s is None:
                return 0
            counts = (s["pending"], s["running"])
            if counts != last_counts:
                last_counts = counts
                last_change = time.time()
            if s["pending"] == 0 and s["running"] == 0:
                quiet += 1
                if quiet >= quiet_for:
                    return int(time.time() - t0)
            else:
                quiet = 0
                in_hand = (self.health().get("distillation") or {}).get("in_hand") or []
                for item in in_hand:
                    prog = item.get("progress") or {}
                    phase = str(prog.get("phase") or "")
                    if phase.startswith("waiting:") and (item.get("stage") in match_stages or not item.get("stage")):
                        say(f"{stage}: stopping drain because Memory Builder is blocked ({phase})")
                        return int(time.time() - t0)
                if time.time() - last_change > NO_PROGRESS_S:
                    say(f"{stage}: no queue progress for {NO_PROGRESS_S}s ({counts}); stopping drain")
                    return int(time.time() - t0)
            time.sleep(POLL_S)


def _builder_node_miner_ready(builder_url: str | None) -> tuple[bool, str]:
    """Query Memory Builder /health to see whether node_miner is connected or running locally."""
    url = (builder_url or os.environ.get("DT_MEMORY_BUILDER") or "http://127.0.0.1:8702").rstrip("/")
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=5) as r:
            body = json.loads(r.read())
    except Exception as e:
        return False, f"models.node_miner is not set and memory builder health check failed ({type(e).__name__})"
    nm = (body.get("models") or {}).get("node_miner") or {}
    state = nm.get("state")
    if state in ("local model", "connected"):
        return True, state
    return False, nm.get("why") or "models.node_miner is not connected"


def stage_unconfigured_reason(svc: Service, stage: str, builder_url: str | None = None) -> str | None:
    """Return a plain reason to skip `stage` when a required model is unconfigured, or None if ready."""
    if stage == "intake":
        return None
    raw = svc.settings()
    entries = raw.get("settings") if isinstance(raw, dict) else None
    if not isinstance(entries, dict):
        return None

    def configured(key: str) -> bool:
        entry = entries.get(key)
        return isinstance(entry, dict) and isinstance(entry.get("value"), dict)

    mem_resilience = os.environ.get("DT_FLAG_MEM_RESILIENCE", "").strip().lower() in ("1", "true", "on", "yes")
    if stage == "narrate":
        missing = [k for k in ("models.narrator", "models.summarizer") if not configured(k)]
        if not mem_resilience and not configured("models.embedder"):
            missing.append("models.embedder")
        if missing:
            return ", ".join(missing) + " not configured"
        return None
    if stage == "title":
        if not configured("models.titler"):
            return "models.titler is not configured"
        return None
    if stage == "read_batch":
        if not configured("models.embedder"):
            return "models.embedder is not configured"
        if configured("models.node_miner"):
            return None
        ok, why = _builder_node_miner_ready(builder_url)
        return None if ok else why
    return None


#: A tool's own cost line, which the queue already parses to know what a job wrote:
#: `... cost — ...; writes: nodes 3 writes (3 rows), edges 2 writes (1 row)`.
COST = re.compile(r"writes:\s*(.+)$")
PAIR = re.compile(r"(\w+) (\d+) writes?")


#: What the service itself logs for an in-process write: `store write :: raw 21 rows -> version 3048`.
INPROC = re.compile(r"store write :: (\w+) (\d+) rows? -> version")


def writes_in_process(unit: str, log_path: pathlib.Path, since: str) -> dict[str, int]:
    """Intake's writes, which no job log holds.

    Intake is the one stage that is not a subprocess — it runs inside the service — so it prints no
    cost line and has no job log to parse. Its writes are in the service's own output. Under the
    systemd unit that is the journal; when the service is started by hand it is `run-prod.log`. Both
    are tried, journal first, because that is where it lives now.

    Without this the diagnostic shows a dash against 50 jobs, which reads as "did nothing" rather
    than "measured somewhere else".

    **This is only attributable because one stage runs at a time.** The service writes a `jobs` row
    for every job of every stage, so a window with two stages in it cannot say which wrote what. The
    cycle drains stages one at a time, which is what makes the count belong to the phase. Read over
    a wider window it is the service's total and nothing more."""
    out: Counter = Counter()
    lines: list[str] = []
    # Epoch seconds, not an ISO string: `journalctl --since` reads a bare timestamp as LOCAL time,
    # so a UTC one lands in the future, matches nothing, and falls through to the fallback file,
    # which would over-count earlier writes against this phase.
    stamp = f"@{int(datetime.fromisoformat(since).timestamp())}"
    try:
        r = subprocess.run(["journalctl", "--user", "-u", unit, "--since", stamp,
                            "--no-pager", "-o", "cat"], capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            lines = r.stdout.splitlines()
    except Exception:
        pass
    if not lines and log_path.exists():
        # The hand-started service writes a file instead. Take only the lines at or after `since`,
        # by the ISO stamp the service puts on its request lines; an unfiltered read of this file is
        # the whole history and is never the answer to "what did this phase do".
        keep = False
        for line in log_path.read_text(errors="replace").splitlines()[-50000:]:
            if not keep and line[:19] >= since[:19] and line[:4].isdigit():
                keep = True
            if keep:
                lines.append(line)
    for line in lines:
        m = INPROC.search(line)
        if m:
            out[m.group(1)] += 1
    return dict(out)


def writes_from_logs(svc: "Service", stage: str, since: str) -> dict[str, int]:
    """What the jobs of this phase say THEY wrote, from their own cost lines.

    Version deltas cannot be used for this. Processing and upkeep are two systems on two timers, so
    a table's version can move for a reason that has nothing to do with the phase being measured —
    which is exactly what happened on the first production cycle, where the upkeep's record claimed
    the cycle's writes as its own. A tool's cost line is the only account of a job that belongs to
    that job."""
    out: Counter = Counter()
    for j in svc.jobs(stage, "done"):
        if since and (j.get("finished") or "") < since:
            continue
        try:
            log = svc.log(j["id"])
        except Exception:
            continue
        for line in log.splitlines():
            if "cost" in line and "writes:" in line:
                m = COST.search(line)
                if m:
                    for table, n in PAIR.findall(m.group(1)):
                        out[table] += int(n)
    return dict(out)


def versions(db, names: list[str]) -> dict[str, int]:
    """Each table's current version. The difference across a phase is the number of commits it made."""
    out = {}
    for n in names:
        try:
            out[n] = db.open_table(n).version
        except Exception:
            pass
    return out


def delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    return {k: after[k] - before[k] for k in after if after.get(k, 0) - before.get(k, 0) > 0}


def backlog(db) -> list[str]:
    """Sessions that are in the store, are ours to distil, and have never been narrated.

    The cycle used to ask the QUEUE what to do, and the queue only ever hears about a session when an
    intake finishes. So a conversation that landed in `raw` before the pipeline existed, or whose
    narrate was never enqueued, was invisible for good: 679 of them, every one already ingested and
    ready, while the board showed "nothing new" at every station and the coverage figure sat at 52%
    for weeks. Asking the store instead is the whole fix — the same fix `has_work` is for the read.

    `policy.py` decides whose they are, so the exclusion lives in one file and this cannot quietly
    start distilling agent runs.
    """
    import policy
    stats = db.open_table("session_stats").search().select(
        policy.stats_columns(db)).limit(200000).to_list()
    done = {r["session"] for r in
            db.open_table("digest_run").search().select(["session"]).limit(200000).to_list()}
    # A session with no reply is not a short conversation, it is not a conversation:
    # agent bookkeeping rows, a command, or a line typed that nothing answered. The classifier's
    # `no-conversation` class handles this so the cycle and the service give the same answer.
    # `with_turns` counts what it needs from `raw`.
    #
    # This is distinct from a minimum size floor: a two-turn search is a conversation and is
    # distilled. This separates thin conversations from non-conversations.
    classes = policy.load()
    return sorted(r["session"] for r in policy.with_turns(db, stats)
                  if policy.classify(r, classes)["verdict"] == "distil"
                  and r["session"] not in done)


def distil_only(db, sessions: list[str]) -> list[str]:
    """The sessions whose class is `distil`, asked of the classifier: the read phase
    reads only conversations, whatever touched them. Any previously narrated sub-agent
    is left as it is, never read."""
    import policy
    if not sessions:
        return []
    want = set(sessions)
    stats = [r for r in db.open_table("session_stats").search().select(
        policy.stats_columns(db)).limit(200000).to_list()
        if r["session"] in want]
    classes = policy.load()
    return sorted(r["session"] for r in policy.with_turns(db, stats, only_these=True)
                  if policy.classify(r, classes)["verdict"] == "distil")


def has_work(db, run_id: str) -> bool:
    """Whether reading this run would write anything: something new, changed or gone under it, or an
    object it owns that carries no read receipt. The same test the reader itself applies before it
    decides to commit — asked here so a run with nothing to do never enters the batch."""
    import reader
    if reader.is_live(db):              # a table bucket: the run's live objects not yet read
        try:
            session = reader.run_session(db, run_id)
            objs = reader.live_run_objects(db, run_id, session)
            return any(o["id"] not in reader.live_already_read(session, run_id, objs) for o in objs)
        except Exception:
            return True
    try:
        p = reader.pending(db, run_id)
    except Exception:
        return True                     # cannot tell -> let the reader look; it is the cheap case
    if p["fresh"] or p["changed"] or p["gone"]:
        return True
    try:
        return bool(reader.unread_objects(db, run_id, p))
    except Exception:
        return True


def runs_to_read(db, sessions: list[str]) -> list[str]:
    """The newest run of each session, whatever narrated its first beats — what `read-many` takes."""
    import narration
    out = []
    for s in sorted(set(sessions)):
        try:
            r = narration.newest_run(db, s)
        except Exception:
            r = None
        if r:
            out.append(r["run_id"])
    return out


def run_cycle(
    svc: Service,
    db,
    state: pathlib.Path,
    *,
    base: str,
    unit: str,
    service_log: pathlib.Path,
    builder_url: str | None = None,
) -> dict:
    """Execute one full pass over WORK, read_batch (when node_miner is ready), and loose_ends."""
    tables = sorted(store.table_names(db))
    report: dict = {"started": now(), "base": base, "bucket": os.environ.get("S3_BUCKET", ""),
                    "phases": []}
    t_cycle = time.time()
    # Everything is paused for the duration except the stage being drained.
    for s in WORK:
        svc.pause(s)

    # ---- the work, one stage at a time -------------------------------------------------
    for stage in WORK:
        skip_why = stage_unconfigured_reason(svc, stage, builder_url)
        if skip_why:
            say(f"{stage}: skipped ({skip_why})")
            report["phases"].append({"phase": stage, "seconds": 0, "jobs": 0, "skipped": skip_why,
                                     "writes": {}, "versions_moved": {}})
            continue
        t0 = time.time()
        v0 = versions(db, tables)
        started_at = now()
        if stage == "intake":
            svc.queue_all("intake")          # every spooled session, queued in one write; progress checked
        if stage == "narrate":
            refused = 0
            for sess in backlog(db):
                try:
                    svc.enqueue("narrate", session=sess)
                except urllib.error.HTTPError as e:
                    if e.code != 409:
                        raise
                    refused += 1     # the service's classifier said no; it is the one that decides
            if refused:
                say(f"narrate: the service refused {refused} session(s) the classifier does not distil")
        n_before = len(svc.jobs(stage, "pending"))
        svc.resume(stage)
        secs = svc.drain(stage)
        svc.pause(stage)
        v1 = versions(db, tables)
        ph = {"phase": stage, "seconds": int(time.time() - t0), "jobs": n_before,
              "drain_seconds": secs,
              "writes": (writes_from_logs(svc, stage, started_at) if stage != "intake"
                         else writes_in_process(unit, service_log, started_at)),
              "versions_moved": delta(v0, v1)}   # the store as a whole, upkeep included
        report["phases"].append(ph)
        say(f"{stage}: {ph['jobs']} jobs, {ph['seconds']}s, writes {ph['writes'] or 'none'}")

    # ---- the read, as one batch --------------------------------------------------------
    read_skip = stage_unconfigured_reason(svc, "read_batch", builder_url)
    if read_skip:
        say(f"read_batch: skipped ({read_skip})")
        report["phases"].append({"phase": "read_batch", "seconds": 0, "jobs": 0, "runs": 0,
                                 "skipped": read_skip, "writes": {}, "versions_moved": {}})
    else:
        t0 = time.time()
        t_read_start = now()
        v0 = versions(db, tables)
        # What needs reading is a question for the STORE, not for the queue.
        #
        # A run needs reading when its beats or tiles are new, changed or gone, or when an object
        # under it has no read receipt. `reader.pending` answers exactly that from ids and text,
        # before any vector is fetched, so asking it per run is cheap and — unlike the queue — true.
        touched = {j["session"] for st in ("narrate", "title") for j in svc.jobs(st, "done", 400)
                   if j.get("session")}
        try:                                       # include sessions a loose-ends check found unread
            import loose_ends
            touched |= set(loose_ends.waiting_reads(state))
        except Exception as e:
            say(f"loose ends: the unread it found could not be added ({e})")
        sessions = distil_only(db, sorted(touched))
        runs = [r for r in runs_to_read(db, sessions) if has_work(db, r)]
        list_file = state / "read_batch.txt"
        list_file.write_text("\n".join(runs) + ("\n" if runs else ""))
        say(f"read: {len(sessions)} sessions -> {len(runs)} runs -> {list_file}")
        if runs:
            svc.enqueue("read_batch")
            svc.resume("read_batch")
            svc.drain("read_batch")
            svc.pause("read_batch")
        v1 = versions(db, tables)
        report["phases"].append({"phase": "read_batch", "seconds": int(time.time() - t0),
                                 "jobs": 1 if runs else 0, "runs": len(runs),
                                 "writes": writes_from_logs(svc, "read_batch", t_read_start),
                                 "versions_moved": delta(v0, v1)})
        say(f"read_batch: {len(runs)} runs, {int(time.time() - t0)}s")

    # ---- the hour's loose ends ---------------------------------------------------------
    # Last, after the hour's narration, titles and read, the conversations that changed are checked: messages
    # narration has not reached, pieces never read, a title older than what it stands on. What is found is
    # queued as the usual jobs, which run next hour (a piece never read goes into next hour's read); the
    # findings are at the service's /loose-ends. Grown beats are handled inside narration. A failed check
    # is said and the cycle goes on.
    t0 = time.time()
    try:
        import loose_ends
        le = loose_ends.hour(db, loose_ends.Service(base), state)
        report["phases"].append({"phase": "loose_ends", "seconds": int(time.time() - t0), "jobs": 0,
                                 "checked": le["checked"], "found": len(le["findings"]), "writes": {}})
    except Exception as e:
        say(f"loose ends: the hourly check failed ({type(e).__name__}: {e}); the cycle goes on")

    report["seconds"] = int(time.time() - t_cycle)
    report["finished"] = now()
    out = state / "cycles" / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))

    print()
    print(f"  {'phase':<12} {'jobs':>6} {'seconds':>8}  writes (new versions, by table)")
    for ph in report["phases"]:
        w = ", ".join(f"{k} {v}" for k, v in sorted(ph.get("writes", {}).items(), key=lambda kv: -kv[1]))
        note = f"skipped: {ph['skipped']}" if ph.get("skipped") else (w or "—")
        print(f"  {ph['phase']:<12} {ph.get('jobs', 0):>6} {ph['seconds']:>8}  {note}")
    print(f"  {'CYCLE':<12} {'':>6} {report['seconds']:>8}  -> {out}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.environ.get("CYCLE_BASE", "http://127.0.0.1:8701"))
    ap.add_argument("--state", default=os.environ.get("STATE_DIR", "state"))
    ap.add_argument("--unit", default=os.environ.get("DT_UNIT", "dt-service.service"),
                    help="the service's systemd unit, for intake's writes")
    args = ap.parse_args()

    state = pathlib.Path(args.state)
    if not state.is_absolute():
        state = (HERE / ".." / ".." / state).resolve()
    lock = state / "cycle.lock"
    state.mkdir(parents=True, exist_ok=True)

    # One cycle at a time. A stale lock from a killed cycle is taken over, and said out loud.
    if lock.exists():
        try:
            held = json.loads(lock.read_text())
            alive = pathlib.Path(f"/proc/{held['pid']}").exists()
        except Exception:
            held, alive = {}, False
        if alive:
            say(f"a cycle started {held.get('at')} is still running (pid {held['pid']}) — waiting for "
                f"the next hour, as agreed")
            return
        say(f"taking over a lock left by pid {held.get('pid')} at {held.get('at')} — that cycle died")
    lock.write_text(json.dumps({"pid": os.getpid(), "at": now()}))

    svc = Service(args.base)
    # Route buffer reads and map searches made by this script to the service it drives.
    os.environ.setdefault("DT_STORE_SERVICE", args.base)
    # Where the service prints its own writes. The unit logs to the journal, so this is only read
    # when it is there; a missing file costs the intake row its writes and nothing else.
    service_log = (HERE / ".." / ".." / "run-prod.log").resolve()
    db = store.connect()
    try:
        run_cycle(svc, db, state, base=args.base, unit=args.unit, service_log=service_log)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
