"""distillation_service.py — the distillation service: one program, always running, that does the distillation.

    uv run --with … python distillation_service.py --store http://127.0.0.1:8112 [--port 8122]

It loads the tools and the reader's model once, then connects to the store service's `GET /work`: a stream, held
open, that hands it one job at a time — `narrate`, `read`, `title`, or `decide`. It runs each job with the same
code the store service used to start as a program per job (`dofm.py digest-run`, `reader.py session` /
`read-many`, `title_generator.py`, `policy.py`'s verdict), reports `POST /jobs/:id/progress` while it works and
`POST /jobs/:id/done` when it ends. A restart of this program is a reconnect: the store service sends again what
was in hand.

What each job keeps (the page's settled rules):
  * its cap of model calls (`DT_MODEL_CALL_CAP`, sent with the job) and 4 tries per call, counted per job;
  * nothing is killed on a timer: progress is reported every few seconds, and the store service watches it;
  * one job at a time, so one reader at a time; the reader's model is loaded once, whatever the number of jobs;
  * each stage keeps its own reads and writes of the store.

Its own API: `GET /health`, `POST /express`, `POST /cover` and `POST /tokens`, each answered on its
own thread beside the job in hand, reading only through the Datalake Service. Jobs reach it only through `/work`. It answers at once from start: until it
has read the Datalake Service's settings, 200 with `status` "waiting for the Datalake Service" (it keeps asking);
while it loads its tools, "loading the tools"; after, the full answer.

Bootstrap configuration: the Datalake Service's address, its health port, its state folder, the
"reachable" switch and SeaweedFS from `~/.pioneer/config` (`PIONEER_CONFIG` names another), the instance's
environment winning (several stores on one machine, each from its own instance file), and the storage keys from
the environment (`S3_MEMORY_BUILDER_ACCESS_KEY` / `S3_MEMORY_BUILDER_SECRET_KEY`, else today's `S3_ACCESS_KEY` /
`S3_SECRET_KEY`). Each value's source is printed; a key's value never is.

What fulfils each task type (model, address, key name) it reads from the store's settings, `models.<task_type>`,
at start and from `GET /settings/events` after: a change applies from the next call. A job whose task types are not
connected waits, reporting why, until they are (`STAGE_NEEDS`); nothing falls back to the roles file's model.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import pathlib
import queue
import re
import resource
import sys
import threading
import time
import tomllib
import traceback
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = pathlib.Path(__file__).resolve().parent
SPIKE = HERE.parents[1]

#: The task types each job's stage calls: a job waits while any of them is not connected.
STAGE_NEEDS = {"narrate": ("narrator", "summarizer", "embedder"), "title": ("titler",),
               "read": ("embedder", "node_miner")}


def _mem_resilience_on() -> bool:
    return os.environ.get("DT_FLAG_MEM_RESILIENCE", "").strip().lower() in ("1", "true", "on", "yes")


def stage_needs(stage: str) -> tuple[str, ...]:
    """Task types required before a stage may run.

    In resilience mode, narration places text-only beats and tiles into the Hot Buffer and defers
    embedding to the background vector sweeper, so narration only requires narrator and summarizer.
    """
    if stage == "narrate" and _mem_resilience_on():
        return ("narrator", "summarizer")
    return STAGE_NEEDS.get(stage, ())
#: Task types whose unset setting is not "not connected" where a local model can stand in: the Node Miner, only
#: when the local-models add-on is installed and its model is here (`reader.local_model_available`, detected).
LOCAL_WHEN_UNSET = ("node_miner",)
#: How often a waiting job looks again, and reports that it waits.
WAIT_S = 5

#: The store stage each /work stage runs, as written in stages.toml (the arguments are the file's, one source).
STAGE_OF = {"narrate": "narrate", "title": "title", "read": "read"}
#: A cost line as the tools print it: `writes: hot_buffer 3 writes (12 rows), digest_run 1 write (1 row)`.
WRITES = re.compile(r"(\w+) (\d+) writes?")
PROGRESS_EVERY_S = 5
#: Worker threads that answer policy decisions. A save sends one decision per session all at once;
#: bounding concurrency prevents unbounded per-thread memory growth under large backlogs.
DECIDERS = 4


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def say(msg: str) -> None:
    print(f"{now()} distillation :: {msg}", flush=True)


def rss_mb() -> float:
    try:
        for line in pathlib.Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


# ---- bootstrap configuration -----------------------------------------------------------------------------------

DATALAKE_PORT, MEMORY_BUILDER_PORT, S3_PORT, CATALOG_PORT = 8701, 8702, 8703, 8704


def expand_home(p: str, home: str | None) -> str:
    return str(pathlib.Path(home) / p[2:]) if p.startswith("~/") and home else p


def resolve_bootstrap(env: dict, config_text: str | None) -> dict:
    """What the Memory Builder Service starts from: `{name: (value, source)}` for `store`, `port`, `host`,
    `STATE_DIR` and the `S3_*` the tools read. The environment wins (the instance file, today's variables), then
    the bootstrap file's tables, then today's defaults. A table the file does not hold says nothing; one it holds
    gives its keys' release defaults. Pure: `main` reads the file and applies the answer."""
    doc = tomllib.loads(config_text) if config_text else {}
    get = lambda k: (env.get(k) or "").strip() or None          # noqa: E731
    dl, mb, sw = doc.get("datalake"), doc.get("memory_builder"), doc.get("seaweedfs")
    out: dict = {}
    # the Datalake Service: today's DT_STORE_SERVICE or the instance's PORT, else the file, else as before
    if get("DT_STORE_SERVICE"):
        out["store"] = (get("DT_STORE_SERVICE"), "the environment (DT_STORE_SERVICE)")
    elif get("PORT"):
        out["store"] = (f"http://127.0.0.1:{get('PORT')}", "the environment (PORT)")
    elif isinstance(dl, dict) and (dl.get("address") or "").strip():
        out["store"] = (dl["address"].strip(), "~/.pioneer/config (datalake.address)")
    elif isinstance(dl, dict):
        out["store"] = (f"http://127.0.0.1:{int(dl.get('port', DATALAKE_PORT))}", "~/.pioneer/config (datalake.port)")
    else:
        out["store"] = ("http://127.0.0.1:8112", "as before")
    # its health port: today's DT_DISTILL_PORT, or the instance's PORT + 10, else the file
    if get("DT_DISTILL_PORT"):
        out["port"] = (int(get("DT_DISTILL_PORT")), "the environment (DT_DISTILL_PORT)")
    elif get("PORT"):
        out["port"] = (int(get("PORT")) + 10, "the environment (PORT + 10)")
    elif isinstance(mb, dict):
        out["port"] = (int(mb.get("port", MEMORY_BUILDER_PORT)), "~/.pioneer/config (memory_builder.port)")
    else:
        out["port"] = (8122, "as before")
    # the "reachable" switch, its health port only: it calls out, nothing calls in
    if get("DT_DISTILL_BIND"):
        out["host"] = (get("DT_DISTILL_BIND"), "the environment (DT_DISTILL_BIND)")
    elif isinstance(mb, dict):
        out["host"] = ("0.0.0.0" if mb.get("reachable") is True else "127.0.0.1", "~/.pioneer/config (memory_builder.reachable)")
    else:
        out["host"] = ("127.0.0.1", "as before")
    # its state folder
    if get("STATE_DIR"):
        out["STATE_DIR"] = (get("STATE_DIR"), "the environment (STATE_DIR)")
    elif isinstance(mb, dict):
        data = doc.get("data") if isinstance(doc.get("data"), str) else "~/.pioneer/data"
        out["STATE_DIR"] = (str(pathlib.Path(expand_home(data, env.get("HOME"))) / "memory-builder"), "~/.pioneer/config (data)")
    # SeaweedFS connection settings opened by the Memory Builder Service
    for var, key, default in (("S3_ENDPOINT", "s3_port", S3_PORT), ("S3_CATALOG", "catalog_port", CATALOG_PORT)):
        if get(var):
            out[var] = (get(var), f"the environment ({var})")
        elif isinstance(sw, dict):
            out[var] = (f"http://127.0.0.1:{int(sw.get(key, default))}", f"~/.pioneer/config (seaweedfs.{key})")
    for var, key in (("S3_BUCKET", "bucket"), ("S3_NAMESPACE", "namespace")):
        if get(var):
            out[var] = (get(var), f"the environment ({var})")
        elif isinstance(dl, dict) and (dl.get(key) or "").strip():
            out[var] = (dl[key].strip(), f"~/.pioneer/config (datalake.{key})")
    # its own storage identity, else today's shared one
    for var, new in (("S3_ACCESS_KEY", "S3_MEMORY_BUILDER_ACCESS_KEY"), ("S3_SECRET_KEY", "S3_MEMORY_BUILDER_SECRET_KEY")):
        if get(new):
            out[var] = (get(new), f"the secrets ({new})")
        elif get(var):
            out[var] = (get(var), f"today's name {var} (fallback)")
    return out


SECRET = ("S3_ACCESS_KEY", "S3_SECRET_KEY")


def apply_bootstrap(resolved: dict) -> None:
    """Put the resolved values the tools read into this process's environment, saying where each came from (never
    a key's value)."""
    for name, (value, source) in resolved.items():
        if name in SECRET:
            say(f"bootstrap: {name} from {source} (set)")
        else:
            say(f"bootstrap: {name} = {value} from {source}")
        if name.isupper():
            os.environ[name] = str(value)


def read_config() -> str | None:
    path = os.environ.get("PIONEER_CONFIG") or (str(pathlib.Path.home() / ".pioneer" / "config"))
    try:
        text = pathlib.Path(path).read_text()
        say(f"bootstrap: {path} read")
        return text
    except FileNotFoundError:
        say(f"bootstrap: {path} is not there; the environment and today's defaults")
        return None


# ---- the model services (packaging stage 1) -------------------------------------------------------------------

def start_bindings(store: str):
    """Read the store's `models.*` settings once and follow their changes; hand them to the tools. None: the store
    has no settings calls (an older store service), and the roles file binds, as before."""
    import model_bindings
    import narrate
    attempt = 0
    while True:                                         # a Datalake Service not up yet is asked again, for ever
        try:
            b = model_bindings.load(store)
            break
        except Exception as e:                          # noqa: BLE001
            if attempt % 10 == 0:
                say(f"settings: {store}/settings did not answer ({type(e).__name__}); asking again")
            attempt += 1
            time.sleep(2)
    if b is None:
        say(f"settings: {store} has no settings calls; the roles file binds every task type, as before")
        return None
    narrate.BINDINGS = b
    for t in b.tasks():
        v = b.get(t)
        say(f"settings: models.{t} " + (f"{v.get('model')} at {v.get('url')} ({v.get('protocol')}"
                                        + (f", key {v.get('key_env')}" if v.get("key_env") else "") + ")"
                                        if v else "not connected"))
    threading.Thread(target=model_bindings.follow, args=(store, b, say), daemon=True).start()
    return b


def not_connected(needs) -> list[str]:
    """The reasons the task types `needs` cannot be called now; [] when every one can."""
    import narrate
    out = []
    for t in needs:
        bound, why = narrate.binding(t)
        if bound is None:
            if t in LOCAL_WHEN_UNSET and "not set" in why:
                import reader
                ok, why_local = reader.local_model_available()
                if not ok:
                    out.append(f"models.{t} is not set and {why_local} (not connected)")
            else:
                out.append(why)
        elif bound and bound.get("key_env") and not os.environ.get(bound["key_env"]):
            out.append(f"models.{t} names the key {bound['key_env']}, which is not set on this machine")
    return out


def models_health() -> dict:
    """Each task type's state, for /health: connected (its model and address), or not connected and why."""
    import narrate
    b = narrate.bindings() if narrate.BINDINGS is not None else None
    if b is None:
        return {"source": "the roles file (no settings calls)"}
    out = {}
    for t in b.tasks():
        v = b.get(t)
        why = not_connected([t])
        if v is None and t in LOCAL_WHEN_UNSET and not why:
            out[t] = {"state": "local model"}
        elif v is None or why:
            out[t] = {"state": "not connected", "why": (why or [f"models.{t} is not set"])[0]}
        else:
            out[t] = {"state": "connected", "model": v.get("model"), "url": v.get("url")}
    return out


class Service:
    def __init__(self, store: str, stages_file: pathlib.Path, state_dir: str):
        self.store = store.rstrip("/")
        self.stages = tomllib.loads(stages_file.read_text()).get("stages", {})
        self.state_dir = state_dir
        self.jobs: queue.Queue = queue.Queue()
        self.decisions: queue.Queue = queue.Queue()
        self.connected = False
        self.current: dict | None = None
        self.done_count = 0
        self.started = time.time()
        self.lock = threading.Lock()
        # loaded once, here, for the life of the program
        say("loading the tools")
        t0 = time.time()
        import narrate                      # preload the model-call layer, its counter and cap
        import dofm                         # preload narration
        import title_generator              # preload the title generator
        import policy                       # preload the narration decision
        import reader
        self.device = os.environ.get("DT_READER_DEVICE", "cuda:0")
        # the reader's local model is loaded by the first reading job of a stretch and released when the stretch
        # ends (work()), never held between passes; unset with no local model, the Node Miner is "not connected"
        # and reading jobs fail fast cleanly instead of blocking the worker
        miner_why = not_connected(("node_miner",))
        if miner_why:
            say(f"the Node Miner is not connected: {miner_why[0]}; reading jobs fail fast until models.node_miner is set")
        say(f"loaded in {time.time() - t0:.1f}s; reader model loads so far: {reader.LOADS}; rss {rss_mb():.0f} MB")

    # ---- the store service's calls -----------------------------------------------------------------------

    def post(self, path: str, body: dict) -> None:
        req = urllib.request.Request(self.store + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"content-type": "application/json"})
        for attempt in range(60):                       # a slow store is asked again, never given up on quickly
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    r.read()
                return
            except urllib.error.HTTPError as e:
                if e.code < 500:
                    say(f"{path}: {e.code} {e.read()[:200]!r}")
                    return
            except Exception as e:                      # noqa: BLE001
                if attempt % 10 == 0:
                    say(f"{path}: {e}; asking again")
            time.sleep(2)

    # ---- the stream ---------------------------------------------------------------------------------------

    def listen(self) -> None:
        """`GET /work`, held open; reconnected whenever it drops. A decision is answered here, at once; every
        other job goes to the worker, which runs one at a time."""
        backoff = 1
        while True:
            try:
                req = urllib.request.Request(self.store + "/work", headers={"accept": "text/event-stream"})
                with urllib.request.urlopen(req, timeout=None) as r:
                    self.connected, backoff = True, 1
                    say(f"connected to {self.store}/work")
                    data = []
                    for raw in r:
                        line = raw.decode("utf-8", "replace").rstrip("\r\n")
                        if line.startswith("data:"):
                            data.append(line[5:].lstrip())
                        elif line == "" and data:
                            self.dispatch(json.loads("\n".join(data)))
                            data = []
            except Exception as e:                      # noqa: BLE001
                if self.connected:
                    say(f"the stream dropped ({e}); reconnecting")
            self.connected = False
            time.sleep(backoff)
            backoff = min(backoff * 2, 30)

    def dispatch(self, job: dict) -> None:
        if job.get("stage") == "decide":
            self.decisions.put(job)
        else:
            self.jobs.put(job)

    # ---- the narration decision ---------------------------------------------------------------------------

    def decide(self, job: dict) -> None:
        """The classifier's verdict for the job's session, from its session record (turns and replies on it), as
        `policy.py verdict` gave it: the same rules file, the same function."""
        import policy
        import store
        t0 = time.time()
        try:
            db = store.connect()
            s = job.get("session") or ""
            quoted = "'" + s.replace("'", "''") + "'"
            rows = (db.open_table("session_stats").search().where(f"session = {quoted}")
                    .select(policy.stats_columns(db)).limit(1).to_list())
            if not rows:
                self.post(f"/jobs/{job['id']}/done", {"status": "done", "result": None,
                                                     "detail": "the store does not hold this session"})
                return
            fact = policy.with_turns(db, rows, only_these=True)[0]
            v = policy.verdicts([json.dumps(fact, default=str)])[0]
            self.post(f"/jobs/{job['id']}/done", {"status": "done", "result": v,
                                                 "detail": f"{v.get('class')} -> {v.get('verdict')} in {time.time() - t0:.2f}s"})
        except Exception as e:                          # noqa: BLE001
            self.post(f"/jobs/{job['id']}/done", {"status": "failed", "error": f"{type(e).__name__}: {e}"})

    # ---- one job ------------------------------------------------------------------------------------------

    def argv_for(self, job: dict) -> list[str]:
        """The job's command as stages.toml writes it (from the script on), its placeholders filled."""
        stage = job["stage"]
        key = STAGE_OF.get(stage)
        if stage == "read" and not job.get("session"):
            key = "read_batch"                          # the pass's batch: the list the hourly pass wrote
        cmd = list((self.stages.get(key) or {}).get("command") or [])
        start = next((i for i, a in enumerate(cmd) if a.endswith(".py")), None)
        if start is None:
            raise RuntimeError(f"stages.toml has no command for {key}")
        args = [a.replace("{session}", job.get("session") or "").replace("{state_dir}", self.state_dir)
                for a in cmd[start:]]
        if stage == "narrate" and job.get("run") and "--run" not in args:
            args += ["--run", job["run"]]
        return args

    def wait_for_models(self, job: dict) -> list[str]:
        """Check that every task type the job calls is configured/available.

        Never spins forever when a required model or local add-on is not configured, because
        holding one unconfigured job blocks the single worker thread and starves configured stages.
        Returns the list of missing-model reasons (empty when ready to run).
        """
        needs = stage_needs(job.get("stage") or "")
        why = not_connected(needs)
        if why:
            say(f"{job['stage']} {job.get('session') or ''} skipped (not connected): {'; '.join(why)}")
            self.post(
                f"/jobs/{job['id']}/progress",
                {"phase": "not_connected: " + "; ".join(why), "calls": 0, "items": 0},
            )
        return why

    def run(self, job: dict) -> None:
        import narrate
        import reader
        why = self.wait_for_models(job)
        if why:
            reason = "; ".join(why)
            self.post(f"/jobs/{job['id']}/done", {
                "status": "failed",
                "exit": 1,
                "calls": 0,
                "tokens_in": 0,
                "tokens_out": 0,
                "wrote": {},
                "error": f"not_connected: {reason}",
                "detail": f"not_connected: {reason}"[:600],
                "log": f"not_connected: {reason}\n",
                "seconds": 0.0,
                "rss_mb": round(rss_mb()),
                "reader_loads": reader.LOADS,
            })
            self.current = None
            return
        argv = self.argv_for(job)
        module = argv[0].removesuffix(".py")
        env = {"JOB_ID": job["id"], "JOB_STAGE": job.get("queue_stage") or job["stage"],
               "JOB_SESSION": job.get("session") or "", "STATE_DIR": self.state_dir,
               "DT_MODEL_CALL_CAP": str(job.get("cap") or os.environ.get("DT_MODEL_CALL_CAP") or "")}
        saved = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        with narrate._CALLS_LOCK:                      # the cap is per job: the counts start again
            narrate.CALLS.clear()
            narrate.clear_job_limit()
            narrate.TOKENS.clear()
            narrate.BEHIND.clear()
        out = io.StringIO()
        state = {"phase": "starting", "stop": False}
        self.current = {"id": job["id"], "stage": job["stage"], "session": job.get("session"), "since": now()}

        def beat():
            while not state["stop"]:
                self.post(f"/jobs/{job['id']}/progress", {"phase": state["phase"], "calls": narrate.calls_made(),
                                                         "items": out.getvalue().count("\n")})
                for _ in range(PROGRESS_EVERY_S * 10):
                    if state["stop"]:
                        break
                    time.sleep(0.1)

        hb = threading.Thread(target=beat, daemon=True)
        hb.start()
        t0, code, error = time.time(), 0, None
        old_argv = sys.argv
        try:
            mod = __import__(module)
            sys.argv = argv
            state["phase"] = f"running {' '.join(argv[:2])}"
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                try:
                    mod.main()
                except SystemExit as e:
                    code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
                    if not isinstance(e.code, int) and e.code is not None:
                        print(e.code)
        except (Exception, narrate.NotConnected) as e:  # noqa: BLE001  not connected: the job fails, saying why
            code, error = 1, f"{type(e).__name__}: {e}"
            out.write(traceback.format_exc())
        finally:
            sys.argv = old_argv
            state["stop"] = True
            hb.join(timeout=10)
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        text = out.getvalue()
        wrote: dict[str, int] = {}
        for line in text.splitlines():
            if "cost" in line and "writes:" in line:
                for table, n in WRITES.findall(line.split("writes:", 1)[1]):
                    wrote[table] = wrote.get(table, 0) + int(n)
        tokens_in = sum(v for (t, kind), v in narrate.TOKENS.items() if kind == "prompt")
        tokens_out = sum(v for (t, kind), v in narrate.TOKENS.items() if kind == "completion")
        self.done_count += 1
        last = next((l for l in reversed(text.strip().splitlines()) if l.strip()), "")
        # a narration run stopped past its own limit is a loop (exit 4), not a failure
        status = "done" if code == 0 else "loop" if (code == 4 and job["stage"] == "narrate") else "failed"
        self.post(f"/jobs/{job['id']}/done", {
            "status": status, "exit": code, "calls": narrate.calls_made(),
            "tokens_in": tokens_in, "tokens_out": tokens_out, "wrote": wrote, "error": error,
            "detail": last[:600], "log": text[-200_000:],
            "seconds": round(time.time() - t0, 1), "rss_mb": round(rss_mb()), "reader_loads": reader.LOADS})
        say(f"{job['stage']} {job.get('session') or ''} -> {status} in "
            f"{time.time() - t0:.1f}s; calls {narrate.calls_made()}; rss {rss_mb():.0f} MB; reader loads {reader.LOADS}")
        self.current = None

    def decide_loop(self) -> None:
        while True:
            self.decide(self.decisions.get())

    def work(self) -> None:
        import narrate
        while True:
            job = self.jobs.get()
            try:
                self.run(job)
            except (Exception, narrate.NotConnected) as e:  # noqa: BLE001
                self.post(f"/jobs/{job['id']}/done", {"status": "failed", "error": f"{type(e).__name__}: {e}"})
            if self.jobs.empty():
                self.release()

    def release(self) -> None:
        """The stretch of work is over: the reader's local model and its GPU memory go back."""
        import reader
        if reader.unload_reader():
            say(f"no work waiting: the reader's model released; rss {rss_mb():.0f} MB")


# ---- its own API: a health check, answering from start ----------------------------------------------------------

#: Before the Service exists: what it is doing. Read by /health; the Service's own answer replaces it once made.
WAITING = "waiting for the Datalake Service"
LOADING = "loading the tools"


class Health:
    """What /health answers. `svc` None: still starting, `phase` says where (WAITING until the Datalake Service's
    settings are read, then LOADING); once the Service is made, the full answer."""

    def __init__(self, store: str):
        self.store, self.phase, self.svc, self.started = store, WAITING, None, time.time()

    def answer(self) -> dict:
        svc = self.svc
        if svc is None:
            return {"ok": True, "status": self.phase, "connected": False, "store": self.store,
                    "uptime_s": int(time.time() - self.started)}
        import reader
        cur = svc.current
        if isinstance(cur, dict):
            cur = {k: v for k, v in cur.items() if k != "session"}
        return {"ok": True, "status": "connected" if svc.connected else "connecting to the Datalake Service's work",
                "connected": svc.connected, "store": svc.store, "current": cur, "jobs_done": svc.done_count,
                "models": models_health(), "reader_loads": reader.LOADS, "rss_mb": round(rss_mb()),
                "uptime_s": int(time.time() - self.started)}


def answer_call(path: str, ask: dict, store: str) -> tuple[int, dict]:
    """HTTP API endpoints: `POST /express` — a conversation read back, worked out here; `POST /cover` — the
    cover a budget would give (`n`, or a `run` or `session` whose beat count the Datalake Service gives); `POST
    /tokens` — the one counter, over `text` or each of `texts`. Each is answered on its own thread, beside the job
    in hand, and reads only through the Datalake Service."""
    import express
    try:
        if path == "/express":
            return 200, express.express(express.Reads(store), run=ask.get("run") or "", session=ask.get("session") or "",
                                        budget=int(ask["budget"]), mode=ask.get("mode"), start=ask.get("start"),
                                        end=ask.get("end"), build_rank=ask.get("build_rank"))
        if path == "/cover":
            n = ask.get("n")
            if n is None:
                info, _ = express.Reads(store).run_blocks(run=ask.get("run") or "", session=ask.get("session") or "")
                n = info["n"]
            return 200, express.cover(int(n), int(ask["budget"]), ask.get("mode"), ask.get("start"), ask.get("end"),
                                      ask.get("build_rank"))
        if path == "/tokens":
            if isinstance(ask.get("texts"), list):
                return 200, {"tokens": [express.tokens(t) for t in ask["texts"]]}
            return 200, {"tokens": express.tokens(ask.get("text") or "")}
        return 404, {"error": "not_found", "message": f"no call {path}"}
    except express.Refused as e:
        return e.status, e.body()
    except (KeyError, TypeError, ValueError) as e:
        return 400, {"error": "invalid", "message": f"{type(e).__name__}: {e}"}


DEFAULT_MAX_BODY_BYTES = 4 * 1024 * 1024


def harden_process() -> None:
    """Disable Linux ptrace and core dumps (`PR_SET_DUMPABLE=0`) at startup (best-effort)."""
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes
        libc = ctypes.CDLL(None)
        if libc.prctl(4, 0, 0, 0, 0) != 0:
            say("warning: prctl(PR_SET_DUMPABLE, 0) returned non-zero")
    except Exception:
        pass


def _parse_authority(raw: str) -> tuple[str, int | None] | None:
    s = raw.strip()
    if not s or any(ch.isspace() or ch in "/\\@" for ch in s):
        return None
    if s.startswith("["):
        end = s.find("]")
        if end < 0:
            return None
        host = s[:end + 1].lower()
        rest = s[end + 1:]
        if not rest:
            return host, None
        if not rest.startswith(":"):
            return None
        try:
            port = int(rest[1:])
        except ValueError:
            return None
        return (host, port) if 1 <= port <= 65535 else None
    if ":" in s:
        host_part, port_part = s.rsplit(":", 1)
        if not host_part or ":" in host_part:
            return None
        try:
            port = int(port_part)
        except ValueError:
            return None
        if not (1 <= port <= 65535):
            return None
        host = host_part.rstrip(".").lower()
        return (host, port) if host else None
    host = s.rstrip(".").lower()
    return (host, None) if host else None


def _parse_origin(raw: str) -> tuple[str, int | None] | None:
    s = raw.strip()
    if not s or s.lower() == "null":
        return None
    if s.startswith("http://"):
        default_port, rest = 80, s[7:]
    elif s.startswith("https://"):
        default_port, rest = 443, s[8:]
    else:
        return None
    if "/" in rest or "?" in rest or "#" in rest:
        return None
    parsed = _parse_authority(rest)
    if parsed is None:
        return None
    host, port = parsed
    return host, (port if port is not None else default_port)


def _authority_allowed(
    host: str,
    opt_port: int | None,
    listen_port: int,
    bind_host: str | None,
    reachable: bool,
    hostname: str,
    allowed_hosts: list[str],
) -> bool:
    import ipaddress
    if listen_port != 0:
        if opt_port is not None:
            if opt_port != listen_port:
                return False
        elif listen_port not in (80, 443):
            return False
    if host in ("localhost", "127.0.0.1", "[::1]"):
        return True
    if bind_host and host == bind_host:
        return True
    for allowed in allowed_hosts:
        if opt_port is not None and (allowed == host or allowed == f"{host}:{opt_port}"):
            return True
        if opt_port is None and allowed == host:
            return True
    if not reachable:
        return False
    try:
        ipaddress.ip_address(host[1:-1] if host.startswith("[") and host.endswith("]") else host)
        return True
    except ValueError:
        pass
    if hostname:
        if host == hostname or host == f"{hostname}.local":
            return True
        parts = host.split(".")
        if len(parts) == 4 and parts[0] == hostname and parts[1] and parts[2] == "ts" and parts[3] == "net":
            return True
    return False


def serve_health(health: Health, port: int, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    """Bind the health port now and answer it on a thread; the server is returned. Its own calls are answered on
    the same port, each request on its own thread (`answer_call`), guarded against DNS rebinding, cross-site
    browser mutations, non-JSON POSTs, and oversized bodies."""
    bind_norm = (host or "127.0.0.1").strip().lower()
    reachable = bind_norm in ("0.0.0.0", "::", "[::]")
    bind_host = None if reachable else (f"[{bind_norm}]" if ":" in bind_norm and not bind_norm.startswith("[") else bind_norm)
    try:
        hostname = pathlib.Path("/proc/sys/kernel/hostname").read_text(encoding="utf-8").strip().rstrip(".").lower()
    except OSError:
        hostname = ""
    allowed_hosts = [h.strip().rstrip(".").lower() for h in os.environ.get("DT_ALLOWED_HOSTS", "").split(",") if h.strip()]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send_json(self, status: int, answer: dict) -> None:
            body = json.dumps(answer).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _check_guard(self, is_post: bool) -> bool:
            listen_port = self.server.server_port
            host_headers = self.headers.get_all("host") or []
            if len(host_headers) > 1:
                self.send_json(400, {"error": "multiple_host_headers", "message": "request carries more than one Host header"})
                return False
            if not host_headers:
                self.send_json(400, {"error": "missing_host", "message": "request is missing a Host header"})
                return False
            parsed_host = _parse_authority(host_headers[0])
            if parsed_host is None:
                self.send_json(400, {"error": "bad_host", "message": "Host header is malformed"})
                return False
            host_name, host_port = parsed_host
            if not _authority_allowed(host_name, host_port, listen_port, bind_host, reachable, hostname, allowed_hosts):
                self.send_json(403, {"error": "forbidden_host", "message": "Host header is not allowed for this service"})
                return False
            if not is_post:
                return True
            for sfs in self.headers.get_all("sec-fetch-site") or []:
                if sfs.strip().lower() == "cross-site":
                    self.send_json(403, {"error": "cross_site_request", "message": "cross-site browser requests are refused"})
                    return False
            origins = self.headers.get_all("origin") or []
            if len(origins) > 1:
                self.send_json(400, {"error": "multiple_origin_headers", "message": "request carries more than one Origin header"})
                return False
            if origins:
                parsed_orig = _parse_origin(origins[0])
                if parsed_orig is None:
                    self.send_json(403, {"error": "forbidden_origin", "message": "Origin header is refused"})
                    return False
                orig_host, orig_port = parsed_orig
                if not _authority_allowed(orig_host, orig_port, listen_port, bind_host, reachable, hostname, allowed_hosts) \
                        or orig_host != host_name or orig_port != host_port:
                    self.send_json(403, {"error": "forbidden_origin", "message": "cross-origin mutating requests are refused"})
                    return False
            ct_raw = (self.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
            if not (ct_raw == "application/json" or (ct_raw.startswith("application/") and ct_raw.endswith("+json"))):
                self.send_json(415, {"error": "unsupported_content_type", "message": "POST routes require Content-Type: application/json"})
                return False
            return True

        def do_GET(self):
            if not self._check_guard(is_post=False):
                return
            if self.path.rstrip("/") != "/health":
                self.send_response(404)
                self.end_headers()
                return
            self.send_json(200, health.answer())

        def do_POST(self):
            if not self._check_guard(is_post=True):
                return
            try:
                max_bytes = int(os.environ.get("DT_BUILDER_MAX_BODY_BYTES") or DEFAULT_MAX_BODY_BYTES)
                if max_bytes < 1:
                    max_bytes = DEFAULT_MAX_BODY_BYTES
            except ValueError:
                max_bytes = DEFAULT_MAX_BODY_BYTES
            try:
                raw_len = self.headers.get("content-length")
                n = int(raw_len) if raw_len is not None else 0
                if n < 0:
                    raise ValueError("negative content-length")
            except ValueError as e:
                self.send_json(400, {"error": "invalid", "message": f"invalid Content-Length: {e}"})
                return
            if n > max_bytes:
                self.send_json(413, {"error": "payload_too_large", "message": f"request body exceeds {max_bytes} bytes"})
                return
            try:
                ask = json.loads(self.rfile.read(n) or b"{}")
            except (ValueError, json.JSONDecodeError) as e:
                self.send_json(400, {"error": "invalid", "message": f"the body is not JSON: {e}"})
                return
            try:
                status, answer = answer_call(self.path.rstrip("/"), ask if isinstance(ask, dict) else {}, health.store)
            except Exception as e:                      # noqa: BLE001  an express never takes the service down
                status, answer = 500, {"error": "express_failed", "message": f"{type(e).__name__}: {e}"}
            self.send_json(status, answer)

    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    say(f"health on http://{host}:{port}/health")
    return server


def main() -> None:
    harden_process()
    if os.environ.get("MALLOC_ARENA_MAX") is None:
        # glibc's arenas are fixed when the process starts: the unit and the test set this; said here when not
        print("distillation :: MALLOC_ARENA_MAX is not set; memory may grow with the threads (the unit sets 2)",
              flush=True)
    boot = resolve_bootstrap(dict(os.environ), read_config())
    apply_bootstrap({k: v for k, v in boot.items() if k.isupper()})
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", default=None, help="the Datalake Service (else as the bootstrap resolves it)")
    ap.add_argument("--port", type=int, default=None, help="its health port (else as the bootstrap resolves it)")
    ap.add_argument("--stages", default=os.environ.get("STAGES_FILE", str(SPIKE / "stages.toml")))
    args = ap.parse_args()
    store = args.store or boot["store"][0]
    port = args.port or boot["port"][0]
    say(f"bootstrap: the Datalake Service at {store} from " + ("--store" if args.store else boot["store"][1]))
    say(f"bootstrap: health port {port} from " + ("--port" if args.port else boot["port"][1])
        + f", on {boot['host'][0]} from {boot['host'][1]}")
    os.environ["DT_STORE_SERVICE"] = store                 # the tools' buffer and map reads go to the same store
    state_dir = os.environ.get("STATE_DIR", "")
    if state_dir and not os.path.isabs(state_dir):
        state_dir = str((SPIKE / state_dir).resolve())
    health = Health(store)
    serve_health(health, port, boot["host"][0])         # answers at once: waiting, until the settings are read
    start_bindings(store)
    health.phase = LOADING
    svc = Service(store, pathlib.Path(args.stages), state_dir)
    health.svc = svc
    threading.Thread(target=svc.work, daemon=True).start()
    for _ in range(DECIDERS):
        threading.Thread(target=svc.decide_loop, daemon=True).start()
    svc.listen()


if __name__ == "__main__":
    main()
