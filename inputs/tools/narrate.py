"""narrate.py — narration primitives (docs/in-flux.md §4 · 1c-1; database-structure.md §5a).

Library of primitives for the unified forward pass — NO standalone narrate loop, NO CLI. The RECIPE
(prompt + knobs) lives in the `narrative_run` table — the database holds the prompt, not this code.
You create a recipe once (`add_recipe`), which stores it and returns its `fingerprint`; the forward
pass reads that recipe and narrates. To try a different prompt you add another recipe — a new row, a
new fingerprint, coexisting with the old. No prompt is ever embedded here.

Views over a session's `raw` rows (grouped into exchanges IN MEMORY, no signal/times files), the
model-call plumbing, recipe storage, and the jobs upsert are all here; the forward pass composes
them.

**Task types.** This is the only way the tools reach an LLM: `llm("narrator")`, `llm("summarizer",
rank=R)`, `llm("titler")`. What fulfils each task type — model, address and key name — is the store's
setting `models.<task_type>` (packaging stage 1: `BINDINGS`, followed by the Memory Builder Service; a program
the store service starts asks `GET /settings` of `DT_STORE_SERVICE` once). The prompt file, mode, temperature,
view, token ceiling and rank overrides stay in a section of `llm-roles.toml` beside this file (or the file
`DT_LLM_ROLES` names). An unset setting is "not connected": the task's calls are refused (`NotConnected`), never
sent to the roles file's model. Only a process with no Datalake Service at all (a test, a tool run by hand) is
bound by the roles file's own `model` and `endpoint`, and it says so once. No code names a model or an endpoint.
Every call goes through `_call`, which counts calls per process and, past `DT_MODEL_CALL_CAP` when it is set,
raises `CallCapReached` instead of sending.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import os
import pathlib
import re
import socket
import sys
import threading
import time
import tomllib
import urllib.request
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone

import store
from schema import Jobs, NarrativeRun, SessionCache

# ---- knob DEFAULTS for a recipe added by hand (config, not the prompt; no model, no endpoint) ----
DEFAULT_TEMP = 0.0
DEFAULT_MODE = "lowthink"   # nothink degenerates; full re-introduces role-bleed at ~4× cost
DEFAULT_VIEW = "signal"     # signal = dialogue + tool-call names; chat-light = dialogue only
CODE_VERSION = "1"          # provenance stamp on a run (which code made the beats) — NOT in the
#   fingerprint. Bump by hand for the record; changing it never re-keys or invalidates cached beats.

MODES = {  # the reasoning params per mode (model-API mapping, not a recipe choice)
    "think":    {"extra": {},                                                   "max": 8000},
    "lowthink": {"extra": {"reasoning_effort": "low"},                          "max": 2500},
    "nothink":  {"extra": {"chat_template_kwargs": {"enable_thinking": False}}, "max": 800},
}


_ENC = None


def _tok(s: str) -> int:
    """Token count — the ONE place measurement lives, for beats, tiles and every budget.

    tiktoken's `cl100k_base`, rather than a per-model tokenizer: every model counts differently and
    maintaining one per model is unnecessary overhead. This is fast (tens of milliseconds on a 300 KB
    text) and general. It is still an APPROXIMATION of what a given server counts — reading slightly
    high on prose and somewhat low on pasted machine output — so a caller checking a limit must leave
    a margin rather than trust it to the token. Falls back to a characters-over-four estimate if
    tiktoken is not installed.
    """
    global _ENC
    if _ENC is None:
        try:
            import tiktoken
            _ENC = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _ENC = False
    if _ENC is False:
        return max(1, len(s) // 4)
    return max(1, len(_ENC.encode(s, disallowed_special=())))


# ---- view rendering: raw rows → the text the narrator reads (source is `raw`, not a file) ----
def _tool_name(text: str) -> str:
    return (text or "").split(":", 1)[0].strip() or "?"


MAX_INPUT_TOK = 40_000     # a single raw message above this is squashed before the model sees it.
#   Inputs of this size are typically pasted logs or dumps rather than conversational signal; the
#   assistant's response to it survives untouched, so the exchange keeps its grounding even where the
#   paste is truncated.


def _squash(text: str, limit: int = MAX_INPUT_TOK) -> tuple[str, dict | None]:
    """A raw message too big to send: keep its head and its tail, drop the middle, say so in place.

    The head is what the person actually typed before pasting; the tail is where they picked the thread
    up again. The middle of a 260,000-character paste is machine output nobody dictated. The `raw` row
    is NEVER changed — a written raw row is a point in history — this is the VIEW handed to the model.
    Returns the text to send and, when it squashed, a record for the error table.
    """
    before = _tok(text)
    if before <= limit:
        return text, None
    keep = len(text)
    for _ in range(40):                       # shrink by halves until the kept text fits the budget
        keep //= 2
        head, tail = text[: keep * 2 // 3], text[-(keep // 3):]
        cut = len(text) - len(head) - len(tail)
        out = f"{head}\n\n[... {cut:,} characters of pasted output removed ...]\n\n{tail}"
        if _tok(out) <= limit:
            return out, {"before_tok": before, "after_tok": _tok(out), "before_chars": len(text),
                         "after_chars": len(out), "removed_chars": cut}
    head = text[: limit * 2]                  # last resort: a hard head-only cut
    out = f"{head}\n\n[... {len(text) - len(head):,} characters of pasted output removed ...]"
    return out, {"before_tok": before, "after_tok": _tok(out), "before_chars": len(text),
                 "after_chars": len(out), "removed_chars": len(text) - len(head)}


_MAIL_BANNER_RE = re.compile(r"^Mail for [^\n]+, from ([^\n]+?)(?:\s+\([^)\n]+\))?\s*$")
_MAIL_FROM_LINE_RE = re.compile(r"^from:[ \t]*(.*)$", re.IGNORECASE)
_HEADER_KEY_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_-]*:[ \t]*")


def _clean_sender(raw: str) -> str:
    s = raw.strip()
    if not s or s.lower() == "an unnamed sender":
        return ""
    if any(ch in s for ch in ("\n", "\r", "\x00")):
        return ""
    return s[:64]


def _mail_sender(text: str) -> str:
    """Extract the sending agent strictly from the top header block of a `("mail", "mail")` row.

    NEVER scans the message body so body text containing `from: ...` cannot spoof attribution.
    Returns `""` when no sender is present in the top header block.
    """
    t = text.lstrip("\r\n")
    if not t:
        return ""
    blocks = re.split(r"\r?\n[ \t]*\r?\n", t, maxsplit=2)
    first = blocks[0]
    first_lines = first.splitlines()
    if not first_lines:
        return ""
    m = _MAIL_BANNER_RE.match(first_lines[0])
    if m:
        # Standard Gateway mail envelope: banner line, blank line, header block (`from:`, `to:`, ...).
        if len(blocks) >= 2:
            hdr_lines = blocks[1].splitlines()
            if hdr_lines and all(_HEADER_KEY_RE.match(ln) for ln in hdr_lines):
                for ln in hdr_lines:
                    fm = _MAIL_FROM_LINE_RE.match(ln)
                    if fm:
                        sender = _clean_sender(fm.group(1))
                        if sender:
                            return sender
                        break
        return _clean_sender(m.group(1))
    # Header-only start (`from: ...`, `to: ...`) with no banner line.
    if all(_HEADER_KEY_RE.match(ln) for ln in first_lines):
        for ln in first_lines:
            fm = _MAIL_FROM_LINE_RE.match(ln)
            if fm:
                return _clean_sender(fm.group(1))
    return ""


def _starts_exchange(row: dict) -> bool:
    """Whether a raw row starts an exchange: non-empty human `("user", "message")` or peer `("mail", "mail")`."""
    role, kind = row.get("role"), row.get("kind")
    return ((role == "user" and kind == "message") or (role == "mail" and kind == "mail")) and bool(
        (row.get("text") or "").strip()
    )


def _render(rows: list[dict], tools: bool, squashed: list | None = None) -> str:
    """A view of an exchange's rows: YOU: / AGENT MAIL (from <sender>): / ASSISTANT: / ASSISTANT (thinking): / `-> [tool: NAME]`.

    Uses the neutral `ASSISTANT:` label rather than a provider-specific name so the narrator works
    consistently across different assistant models.
    Peer-agent mail (`("mail", "mail")`) renders with `AGENT MAIL (from <sender>):` (fallback `AGENT MAIL:`),
    never `YOU:`.
    Tool RESULTS, injected context, task notifications, system notices, and machinery are dropped."""
    out = []
    for r in rows:
        kind, text = r.get("kind"), (r.get("text") or "").strip()
        if r["role"] == "user" and kind == "message":
            if text:
                text, cut = _squash(text)
                if cut is not None:
                    cut["seq"] = r.get("seq")
                    if squashed is not None:
                        squashed.append(cut)
                out.append(f"{'='*70}\nYOU:\n{text}\n")
        elif r["role"] == "mail" and kind == "mail":
            if text:
                text, cut = _squash(text)
                if cut is not None:
                    cut["seq"] = r.get("seq")
                    if squashed is not None:
                        squashed.append(cut)
                sender = _mail_sender(text)
                heading = f"AGENT MAIL (from {sender}):" if sender else "AGENT MAIL:"
                out.append(f"{'='*70}\n{heading}\n{text}\n")
        elif kind == "response":
            if text:
                out.append(f"{'='*70}\nASSISTANT:\n{text}\n")
        elif kind == "thinking":
            if text:
                out.append(f"{'='*70}\nASSISTANT (thinking):\n{text}\n")
        elif kind == "tool_call" and tools:
            out.append(f"    -> [tool: {_tool_name(r.get('text') or '')}]")
    return "\n".join(out) + "\n"


def narratable(row: dict, tools: bool) -> bool:
    """Whether narration narrates this row: `_render` gives it a line. The store keeps the count of these
    rows per conversation with the same rule (`store::narratable`, store/src/rows.rs); both are tested on
    `fixtures/narratable.json`."""
    return bool(_render([row], tools).strip())


#: Cutoff timestamp for historical short-beat growth detection. A beat whose exchange grew only
#: before this cutoff is treated as historical state: it is reported, and re-narrated only when
#: `DT_RENARRATE_OLD=yes` is set.
A_LIVE = os.environ.get("DT_A_LIVE", "2026-10-13T02:57:00+00:00")


def when(ts: str | None) -> datetime | None:
    """A row's or a record's clock as a time, `None` when it has none."""
    if not ts:
        return None
    try:
        t = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def renarrate_old() -> bool:
    """`DT_RENARRATE_OLD=yes`, once set: the old short beats are narrated again."""
    return os.environ.get("DT_RENARRATE_OLD", "").strip().lower() in ("yes", "1", "on")


def is_old(newest: str | None) -> bool:
    """Whether growth whose newest row is at `newest` happened before the cause was stopped. A row with no clock
    counts as old: what cannot be placed is shown, not billed."""
    t, live = when(newest), when(A_LIVE)
    return t is None or live is None or t < live


def grown(db, session: str, spans: dict[int, tuple[int, int]], bounds: list[dict], tools: bool) -> list[dict]:
    """The beats whose exchange now runs past the span they were narrated from, with something narration narrates
    in between. `spans` is each beat's recorded (first_seq, last_seq); `bounds` the
    conversation's exchanges now (`_session_bounds`). Only the rows between a beat's end and its exchange's end are
    read, one query per 32 such gaps; a beat whose exchange did not grow costs nothing.

    Each: {"beat", "was", "now", "rows" (narratable rows in the gap), "newest" (the newest one's clock),
    "old" (it grew before the cutoff timestamp)}."""
    cand = []
    for i, (first, last) in sorted(spans.items()):
        if i >= len(bounds):
            continue
        b = bounds[i]
        if b["first_seq"] == first and b["last_seq"] > last:
            cand.append((i, last, b["last_seq"]))
    if not cand:
        return []
    rows: list[dict] = []
    t = db.open_table("raw")
    for c in range(0, len(cand), RANGE_CLAUSES):
        spans_sql = " OR ".join(f"(seq > {last} AND seq <= {now})" for _, last, now in cand[c:c + RANGE_CLAUSES])
        rows.extend(t.search().where(f"session = {_q(session)} AND ({spans_sql})")
                    .select(["seq", "role", "kind", "text", "ts"]).limit(2_000_000).to_arrow().to_pylist())
    rows.sort(key=lambda r: r["seq"])
    seqs = [r["seq"] for r in rows]
    out = []
    for i, last, now in cand:
        mine = rows[bisect.bisect_right(seqs, last):bisect.bisect_right(seqs, now)]
        said = [r for r in mine if narratable(r, tools)]
        if not said:
            continue                                     # only lines the narrator never sees
        newest = max((r.get("ts") or "" for r in said), default="") or None
        out.append({"beat": i, "was": last, "now": now, "rows": len(said), "newest": newest, "old": is_old(newest)})
    return out


def tail(db, session: str, after: int, tools: bool) -> dict:
    """What narration would narrate past seq `after`: {"rows", "first", "last", "newest", "starts"} —
    how many rows, the first and last seq, the newest clock, and whether one of them starts an exchange (a user
    message or agent mail with text). Reads only that conversation's rows past `after`, of the kinds narration can narrate."""
    rows = (db.open_table("raw").search()
            .where(f"session = {_q(session)} AND seq > {int(after)} AND kind IN "
                   f"('message', 'mail', 'response', 'thinking', 'tool_call')")
            .select(["seq", "role", "kind", "text", "ts"]).limit(2_000_000).to_arrow().to_pylist())
    said = sorted((r for r in rows if narratable(r, tools)), key=lambda r: r["seq"])
    return {"rows": len(said), "first": said[0]["seq"] if said else None, "last": said[-1]["seq"] if said else None,
            "newest": max((r.get("ts") or "" for r in said), default="") or None,
            "starts": any(_starts_exchange(r) for r in said)}


def count_narratable(db, session: str, tools: bool) -> tuple[int, int]:
    """A conversation's narratable count and last narratable seq, from its own rows: what the store's record keeps
    (`narratable`, `narratable_last`), for a record that does not know it yet and a service that cannot count it."""
    t = tail(db, session, -1, tools)
    return t["rows"], (t["last"] if t["last"] is not None else -1)


def _exchanges(rows: list[dict], tools: bool) -> list[dict]:
    """Group raw rows into exchanges — a user-message or agent-mail turn starts one; following rows attach until the
    next. Returns, in order, {first_seq, last_seq, ts, text}: the exchange's raw-row span (materialized
    once) + the starting turn's real wall-clock, so beat text and its ts share one cache row."""
    groups: list[dict] = []
    cur: dict | None = None
    for r in rows:
        starts = _starts_exchange(r)
        if starts:
            if cur:
                groups.append(cur)
            cur = {"rows": [r], "first_seq": r["seq"], "ts": r.get("ts") or ""}
        elif cur is not None:
            cur["rows"].append(r)
    if cur:
        groups.append(cur)
    for g in groups:
        g["last_seq"] = g["rows"][-1]["seq"]
        cuts: list = []
        g["text"] = _render(g["rows"], tools, cuts)
        g["squashed"] = cuts               # empty unless a raw message was too big to send
    return groups


def _bare_interrupt(text: str) -> bool:
    """A YOU-only interruption marker — nothing to narrate; handled in code so the model can't loop."""
    if "ASSISTANT:" in text or "YOU:" not in text:
        return False
    return text.split("YOU:", 1)[-1].strip().lower().startswith("[request interrupted")


# ---- task types: the one door to an LLM -----------------------------------------------------------
ROLES_FILE = pathlib.Path(__file__).resolve().parent / "llm-roles.toml"


class CallCapReached(BaseException):
    """Raised past DT_MODEL_CALL_CAP. A BaseException, so no `except Exception` turns it into a gap."""


class LoopStopped(BaseException):
    """Raised past a run's own limit (`set_job_limit`, 4 × the work the run counted when it started): the calls
    have gone well past what the work needs, so the run is looping. A BaseException, as CallCapReached."""


class NotConnected(BaseException):
    """A task type whose model service is not set (or whose key is not on this machine): nothing is sent. A
    BaseException, so no `except Exception` turns it into a gap; the job waits for the setting."""


#: The store's `models.*` settings, when this process follows them (the Memory Builder Service sets this).
BINDINGS = None
_FETCHED: dict = {}
_SAID: set = set()


def _say_once(msg: str) -> None:
    if msg not in _SAID:
        _SAID.add(msg)
        print(msg, file=sys.stderr, flush=True)


def bindings():
    """Where this process's model services come from: the followed settings, else the store service's settings
    asked once (`DT_STORE_SERVICE`), else None (no Datalake Service: the roles file binds)."""
    if BINDINGS is not None:
        return BINDINGS
    store_url = (os.environ.get("DT_STORE_SERVICE") or "").strip()
    if not store_url:
        return None
    if store_url not in _FETCHED:
        import model_bindings
        try:
            _FETCHED[store_url] = model_bindings.load(store_url)
        except Exception as e:                          # noqa: BLE001
            raise NotConnected(f"llm: the store's settings at {store_url} could not be read ({type(e).__name__}); "
                               f"no model is called") from None
        if _FETCHED[store_url] is None:
            _say_once(f"llm: {store_url} has no settings calls; the roles file binds every task type")
    return _FETCHED[store_url]


def binding(task_type: str) -> tuple[dict | None, str]:
    """The model service a task type is bound to, and the reason when it is None (not connected). `({}, "")`:
    no settings in this process, the roles file binds."""
    b = bindings()
    if b is None:
        return {}, ""
    v = b.get(task_type)
    if v is None:
        return None, f"models.{task_type} is not set in the store's settings (not connected)"
    import model_bindings
    why = model_bindings.refusal(v)
    if why:
        return None, f"models.{task_type}: {why}"
    return v, ""


def vetted(url: str):
    """The opener for one model call: the host resolved, every address vetted, the call pinned to the vetted one,
    no redirect followed (`model_bindings.opener`). A refused address is not connected."""
    import model_bindings
    try:
        return model_bindings.opener(url)
    except model_bindings.Refused as e:
        raise NotConnected(f"llm: {e}") from None


def _send(req, timeout: float):
    """Send one model call: through `vetted`, never `urlopen` directly."""
    return vetted(req.full_url).open(req, timeout=timeout)


def key_header(key_env: str) -> dict:
    """`Authorization: Bearer <the key>` when a key is named; the key's value is read here and never printed."""
    if not key_env:
        return {}
    import model_bindings
    if not model_bindings.key_name_allowed(key_env):
        raise NotConnected(f"llm: {model_bindings.KEY_RULE}")
    key = os.environ.get(key_env)
    if not key:
        raise NotConnected(f"llm: the key {key_env} is not set on this machine (not connected)")
    return {"Authorization": f"Bearer {key}"}


EMBEDDING = "embedding"                     # the one `kind` a section may name; no `kind` is a chat task type
# The keys a section's `settings` leave out: the ones the key already hashes by name, the section's own
# `kind` and `rank` overrides, and `max_tokens`, a call ceiling that today's rule keeps out of the key.
NOT_SETTINGS = ("model", "endpoint", "prompt", "mode", "temperature", "view", "kind", "rank", "max_tokens")


def _settings(sec: dict) -> str:
    """A section's other settings as JSON, sorted keys, no spaces; "" when it has none."""
    rest = {k: v for k, v in sec.items() if k not in NOT_SETTINGS}
    return json.dumps(rest, sort_keys=True, separators=(",", ":")) if rest else ""


@dataclass
class Llm:
    """One task type, as the task-type file binds it now."""
    task_type: str                          # "narrator", "summarizer", "titler", "embedder"
    model: str
    endpoint: str
    prompt: str                             # the text of the task type's prompt file ("" for an embedding)
    mode: str
    temperature: float
    view: str
    max_tokens: int
    kind: str = ""                          # "" (chat) | "embedding"
    width: int = 0                          # an embedding's vector width, fixed for the life of the task type
    normalize: bool = False                 # an embedding's vectors are L2-normalized before they are returned
    settings: str = ""                      # the section's other settings, as `_settings` writes them
    source: str = ""                        # the task-type file it was read from, for the refusals
    key_env: str = ""                       # the NAME of the model service's key ("" = none)
    why: str = ""                           # not "": not connected, and why (nothing is sent, nothing recorded)

    def _connected(self) -> None:
        if self.why:
            raise NotConnected(f"llm: [{self.task_type}] {self.why}")

    @property
    def fingerprint(self) -> str:
        """The provenance record's key, from model, mode, temperature, prompt and view, and the
        settings when there are any."""
        self._connected()
        return _fingerprint(self.prompt, self.model, self.mode, self.temperature, self.view, self.settings)

    def cfg(self, **settings) -> dict:
        """The call settings `_call` takes: the mode's reasoning params, the model, the endpoint, the
        temperature, the token ceiling, and the task type the call is counted under."""
        self._connected()
        c = dict(MODES[self.mode], model=self.model, endpoint=self.endpoint, temp=self.temperature,
                 max=self.max_tokens, task_type=self.task_type, key_env=self.key_env)
        c.update(settings)
        return c

    def record(self, db) -> str:
        """Write this setup's `narrative_run` row the first time it is used (`role` = the task type);
        a setup that already has a row keeps it, and its `created`, untouched. Returns the fingerprint."""
        fp = self.fingerprint
        if "narrative_run" in store.table_names(db):
            t = db.open_table("narrative_run")
            if t.count_rows(f"fingerprint = '{fp}'"):
                return fp
        row = {"fingerprint": fp, "role": self.task_type, "model": self.model, "mode": self.mode,
               "temp": self.temperature, "view": self.view, "prompt": self.prompt,
               "code_version": CODE_VERSION, "created": datetime.now(timezone.utc).isoformat(),
               "settings": self.settings}
        if "narrative_run" not in store.table_names(db):
            db.create_table("narrative_run", schema=NarrativeRun)
        t = db.open_table("narrative_run")
        if "settings" not in t.schema.names:
            # a table made before `settings` existed: a setup with none is written as before; one with
            # settings would lose them, so it is refused, naming the column it needs
            if self.settings:
                raise SystemExit(f"llm: narrative_run has no 'settings' column; the {self.task_type!r} "
                                 f"setup has settings {self.settings} and cannot be recorded without it")
            row.pop("settings")
        t.add([row])
        return fp

    def call(self, user: str, **settings) -> str:
        if self.kind == EMBEDDING:
            raise SystemExit(f"llm: task type {self.task_type!r} is an embedding; call .embed(texts)")
        return _call(user, self.prompt, self.cfg(**settings))

    def embed(self, texts: list[str]) -> list[list[float]]:
        """One request to the task type's endpoint for all of `texts`; a vector per text, in order.
        Counted under DT_MODEL_CALL_CAP like every call; a vector whose length is not `width` is refused,
        naming the section and both widths."""
        if self.kind != EMBEDDING:
            raise SystemExit(f"llm: task type {self.task_type!r} is not an embedding; it has no .embed")
        self._connected()
        texts = list(texts)
        if not texts:
            return []
        body = {"model": self.model, "input": texts}
        req = urllib.request.Request(self.endpoint, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "X-DT-Session": os.environ.get("JOB_SESSION", ""),
                                              **key_header(self.key_env)})
        with _CALLS_LOCK:
            _refuse_past_limit(self.task_type)
            CALLS[self.task_type] += 1
            BEHIND[self.task_type] = (self.model, self.endpoint)
        r = json.loads(_send(req, 600).read())
        u = r.get("usage") or {}
        with _CALLS_LOCK:
            TOKENS[(self.task_type, "prompt")] += int(u.get("prompt_tokens") or 0)
        data = sorted(r.get("data") or [], key=lambda d: d.get("index", 0))
        if len(data) != len(texts):
            raise ValueError(f"llm: [{self.task_type}] asked for {len(texts)} vectors; the endpoint "
                             f"answered {len(data)}")
        out = []
        expected = self.width
        for d in data:
            v = [float(x) for x in d["embedding"]]
            if not v:
                raise ValueError(f"llm: [{self.task_type}] endpoint answered an empty vector")
            if expected > 0 and len(v) != expected:
                raise ValueError(f"llm: [{self.task_type}] expects width = {expected}, but "
                                 f"the endpoint answered a vector of {len(v)}")
            if expected == 0:
                expected = len(v)
            if self.normalize:
                n = sum(x * x for x in v) ** 0.5
                v = [x / n for x in v] if n else v
            out.append(v)
        return out


def roles_file() -> pathlib.Path:
    return pathlib.Path(os.environ.get("DT_LLM_ROLES") or ROLES_FILE)


def llm(task_type: str, rank: int | None = None) -> Llm:
    """The task type as the task-type file binds it now. `rank` applies a `[<type>.rank.<R>]` override.
    Refuses a task type the file does not define, naming the file, before anything is sent."""
    path = roles_file()
    try:
        roles = tomllib.loads(path.read_text())
    except FileNotFoundError:
        raise SystemExit(f"llm: the task-type file {path} does not exist")
    sec = roles.get(task_type)
    # a task type is a section: the release's roles file names no model and no address (the store's settings do)
    if not isinstance(sec, dict):
        defined = ", ".join(k for k, v in roles.items() if isinstance(v, dict))
        raise SystemExit(f"llm: task type {task_type!r} is not defined in {path} (defined: {defined})")
    sec = dict(sec)
    over = (sec.pop("rank", {}) or {}).get(str(rank)) if rank is not None else None
    if over:
        sec.update(over)
    kind = sec.get("kind")
    # what fulfils it: the store's setting (model, address, key name); the roles file only with no settings
    bound, why = binding(task_type)
    key_env = ""
    if bound is None:
        sec["model"], sec["endpoint"] = "", ""
    elif bound:
        want = "embeddings" if kind == EMBEDDING else "chat"
        if bound.get("protocol") != want:
            why = (f"models.{task_type} is a {bound.get('protocol')!r} model service; this task type calls "
                   f"{want!r} (not connected)")
            sec["model"], sec["endpoint"] = "", ""
        else:
            sec["model"], sec["endpoint"] = bound.get("model") or "", bound.get("url") or ""
            key_env = bound.get("key_env") or ""
            if kind == EMBEDDING and isinstance(bound.get("normalize"), bool):
                sec["normalize"] = bound["normalize"]
            if kind == EMBEDDING and isinstance(bound.get("width"), int) and not isinstance(bound.get("width"), bool) and bound["width"] >= 1:
                sec["width"] = bound["width"]
    else:
        _say_once(f"llm: no Datalake Service settings in this process; [{task_type}] is bound by {path}")
    if kind is not None and kind != EMBEDDING:
        raise SystemExit(f"llm: task type {task_type!r} in {path} has kind {kind!r}; known: {EMBEDDING!r}, "
                         f"or no kind for a chat task type")
    if kind == EMBEDDING:
        for key in ("model", "endpoint"):
            if key not in sec:
                raise SystemExit(f"llm: task type {task_type!r} in {path} is an embedding and has no {key!r}")
        for key in ("prompt", "mode", "temperature", "view", "max_tokens"):
            if key in sec:
                raise SystemExit(f"llm: task type {task_type!r} in {path} is an embedding and takes no {key!r}")
        raw_width = sec.get("width")
        if raw_width is None:
            width = 0
        else:
            if not isinstance(raw_width, int) or isinstance(raw_width, bool) or raw_width < 1:
                raise SystemExit(f"llm: task type {task_type!r} in {path} has width {raw_width!r}; it must be a whole "
                                 f"number of at least 1")
            width = raw_width
        normalize = sec.setdefault("normalize", False)
        if not isinstance(normalize, bool):
            raise SystemExit(f"llm: task type {task_type!r} in {path} has normalize {normalize!r}; true or false")
        return Llm(task_type=task_type, model=sec["model"], endpoint=sec["endpoint"], prompt="", mode="",
                   temperature=0.0, view="", max_tokens=0, kind=EMBEDDING, width=width, normalize=normalize,
                   settings=_settings(sec), source=str(path), key_env=key_env, why=why)
    for key in ("model", "endpoint", "prompt", "mode", "temperature"):
        if key not in sec:
            raise SystemExit(f"llm: task type {task_type!r} in {path} has no {key!r}")
    if sec["mode"] not in MODES:
        raise SystemExit(f"llm: task type {task_type!r} in {path} has mode {sec['mode']!r}; "
                         f"known: {', '.join(MODES)}")
    prompt_path = (path.parent / sec["prompt"]).resolve()
    return Llm(task_type=task_type, model=sec["model"], endpoint=sec["endpoint"],
               prompt=prompt_path.read_text(), mode=sec["mode"], temperature=float(sec["temperature"]),
               view=sec.get("view", ""), max_tokens=int(sec.get("max_tokens", MODES[sec["mode"]]["max"])),
               settings=_settings(sec), source=str(path), key_env=key_env, why=why)


# ---- the call, counted and capped ----------------------------------------------------------------
_CALLS_LOCK = threading.Lock()
CALLS: Counter = Counter()          # model requests sent this process, per task type
TOKENS: Counter = Counter()         # (task type, "prompt" | "completion") -> tokens the endpoint reported
BEHIND: dict[str, tuple[str, str]] = {}   # task type -> (model, endpoint) the calls went to


def _cap() -> int | None:
    v = (os.environ.get("DT_MODEL_CALL_CAP") or "").strip()
    return int(v) if v else None


def calls_made() -> int:
    return sum(CALLS.values())


#: Per-run call limit set once a run has counted its work (`dofm.py digest-run`): (calls, what it
#: was worked out from). While set, it replaces DT_MODEL_CALL_CAP for this process's calls; every call counts
#: the same, whatever its task type. None falls back to the fixed cap used by other tools.
JOB_LIMIT: list = [None, ""]
#: The last run's limit, for its report after the run has ended (`end_job_limit`).
LAST_LIMIT: list = [None, ""]


def set_job_limit(calls: int, why: str) -> None:
    JOB_LIMIT[0], JOB_LIMIT[1] = int(calls), why
    LAST_LIMIT[0], LAST_LIMIT[1] = int(calls), why


def end_job_limit() -> None:
    """The run is over: its calls go back under DT_MODEL_CALL_CAP; its limit stays named in its report."""
    JOB_LIMIT[0], JOB_LIMIT[1] = None, ""


def clear_job_limit() -> None:
    """A new job: no limit of a run, none named."""
    end_job_limit()
    LAST_LIMIT[0], LAST_LIMIT[1] = None, ""


def _refuse_past_limit(task: str) -> None:
    """The check before every call (the lock held): past the run's own limit, LoopStopped; else past
    DT_MODEL_CALL_CAP, CallCapReached; the call is not sent."""
    if JOB_LIMIT[0] is not None:
        if calls_made() >= JOB_LIMIT[0]:
            raise LoopStopped(f"the run's limit of {JOB_LIMIT[0]:,} calls ({JOB_LIMIT[1]}) reached: "
                              f"{calls_made():,} model calls made; this {task} call was not sent")
        return
    cap = _cap()
    if cap is not None and calls_made() >= cap:
        raise CallCapReached(f"DT_MODEL_CALL_CAP={cap} reached: {calls_made()} model calls made; "
                             f"this {task} call was not sent")


def count_call(task: str, model: str, endpoint: str) -> None:
    """Count one call made outside `_call` (the Node Miner's service), refusing it past the cap."""
    with _CALLS_LOCK:
        _refuse_past_limit(task)
        CALLS[task] += 1
        BEHIND[task] = (model, endpoint)


def _limit_words() -> str:
    if LAST_LIMIT[0] is not None:
        return f"limit {LAST_LIMIT[0]:,} for this run"
    return f"cap {_cap()}"


def call_summary() -> str:
    """One line with every task type's calls and tokens and the model and endpoint it is bound to: the job's
    record keeps it whole (its detail is its last line)."""
    parts = []
    for t in sorted(CALLS):
        m, e = BEHIND.get(t, ("?", "?"))
        host = re.sub(r"^https?://", "", e).split("/", 1)[0]
        parts.append(f"{t} {CALLS[t]:,} ({m} @ {host}; in {TOKENS[(t, 'prompt')]:,}, out {TOKENS[(t, 'completion')]:,})")
    return f"calls {calls_made():,} ({_limit_words()}): " + ("; ".join(parts) if parts else "none")


def call_report() -> str:
    """The last lines of a pass's log: the calls per task type, and the model and endpoint behind each; then all of
    it on one line (the job record's detail)."""
    if not CALLS:
        return f"model calls: 0 ({_limit_words()})\n{call_summary()}"
    lines = [f"model calls: {calls_made()} ({_limit_words()})"]
    for t in sorted(CALLS):
        m, e = BEHIND.get(t, ("?", "?"))
        lines.append(f"  {t}: {CALLS[t]} call{'' if CALLS[t] == 1 else 's'} -> {m} at {e}; tokens in "
                     f"{TOKENS[(t, 'prompt')]:,}, out {TOKENS[(t, 'completion')]:,}")
    lines.append(call_summary())
    return "\n".join(lines)


def _call(user: str, system: str, cfg: dict) -> str:
    """One chat completion at the task type's endpoint. EVERY request sent (retries included) is
    counted; the request past DT_MODEL_CALL_CAP is not sent and raises CallCapReached."""
    task = cfg.get("task_type") or "?"
    body = {"model": cfg["model"],
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": cfg["temp"], "max_tokens": cfg["max"], "stream": False, **cfg["extra"]}
    req = urllib.request.Request(cfg["endpoint"], data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          # identifies which conversation the call is for in the long-lived
                                          # service process; the model endpoint ignores it
                                          "X-DT-Session": os.environ.get("JOB_SESSION", ""),
                                          **key_header(cfg.get("key_env") or "")})
    for attempt in range(4):
        with _CALLS_LOCK:
            _refuse_past_limit(task)
            CALLS[task] += 1
            BEHIND[task] = (cfg["model"], cfg["endpoint"])
        try:
            r = json.loads(_send(req, 600).read())   # resolved and vetted; no redirect
            u = r.get("usage") or {}
            with _CALLS_LOCK:
                TOKENS[(task, "prompt")] += int(u.get("prompt_tokens") or 0)
                TOKENS[(task, "completion")] += int(u.get("completion_tokens") or 0)
            return (r["choices"][0]["message"].get("content") or "").strip()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(4)


def _fingerprint(prompt: str, model: str, mode: str, temp: float, view: str, settings: str = "") -> str:
    """Hash of the RECIPE — the requested configuration (prompt + knobs + view). The code that renders and
    narrates is deliberately NOT in here: a code change stamps new provenance (CODE_VERSION), it never
    re-keys existing beats, so a minor change never forces rebuilding the narrated database. A different
    recipe → a new fingerprint alongside the old (multi-lens); a fresh run just has no beats under it.
    `settings` (the section's other settings, as `_settings` writes them) is joined on only when it is
    not empty, so every key made before it existed is unchanged. The Rust store loader implements this
    exact same rule; the two must agree."""
    parts = [model, mode, str(temp), prompt, view] + ([settings] if settings else [])
    recipe = "\x1f".join(parts)
    return hashlib.sha256(recipe.encode()).hexdigest()[:16]


def _upsert(db, name: str, model, new_rows: list[dict], keep) -> None:
    """Keep every existing row `keep(r)` is true for, replace the rest (read-existing → filter →
    overwrite, cf. ingest.py). LanceDB tables are created on first write."""
    existing = store.read_rows(db, name) if name in store.table_names(db) else []
    store.write_table(db, name, model, [r for r in existing if keep(r)] + new_rows)


# ---- recipes: the database is the home of the prompt ----
def add_recipe(db, prompt: str, model: str, mode=DEFAULT_MODE,
               temp=DEFAULT_TEMP, view=DEFAULT_VIEW, role="narrate") -> str:
    """Store a recipe (prompt + knobs) as a `narrative_run` row; return its fingerprint. Idempotent —
    the same prompt+knobs hashes to the same fingerprint and re-stores the same row. `role` (narrate |
    rollup) labels the recipe but is NOT hashed — the distinct prompt already separates the two."""
    fp = _fingerprint(prompt, model, mode, temp, view)
    existing = store.read_rows(db, "narrative_run") if "narrative_run" in store.table_names(db) else []
    for r in existing:                       # backfill role on pre-`role` rows so the write is uniform
        r.setdefault("role", "narrate")
    row = {"fingerprint": fp, "role": role, "model": model, "mode": mode, "temp": temp, "view": view,
           "prompt": prompt, "code_version": CODE_VERSION, "created": datetime.now(timezone.utc).isoformat()}
    store.write_table(db, "narrative_run", NarrativeRun,
                      [r for r in existing if r["fingerprint"] != fp] + [row])
    return fp


def get_recipe(db, fp: str) -> dict:
    rows = store.read_rows(db, "narrative_run") if "narrative_run" in store.table_names(db) else []
    hit = next((r for r in rows if r["fingerprint"] == fp), None)
    if not hit:
        raise SystemExit(f"no recipe {fp!r} in narrative_run — add one with `add-recipe`")
    return hit


def list_recipes(db) -> None:
    rows = store.read_rows(db, "narrative_run") if "narrative_run" in store.table_names(db) else []
    if not rows:
        print("(no recipes yet — add one with `add-recipe`)")
        return
    for r in sorted(rows, key=lambda r: r.get("created", "")):
        print(f"  {r['fingerprint']}  {r['model']}/{r['mode']}/{r['view']}  temp={r['temp']}  "
              f"code={r['code_version']}  {r.get('created','')[:19]}")


def _session_rows(db, session: str) -> list[dict]:
    """A single session's `raw` rows (filtered in LanceDB, not the whole 1.35M-row table).

    THE WHOLE HISTORY, text and all. Kept as the reference reading of a session — `sweep` uses it, and
    the equivalence tests build the exchanges both ways from it — but the forward pass does NOT: a live
    session flushes every couple of minutes and this is a scan of everything that ever happened in it.
    `Exchanges` below is the reading the pass uses.
    """
    rows = (db.open_table("raw").search().where(f"session = '{session}'")
            .limit(2_000_000).to_arrow().to_pylist())
    rows.sort(key=lambda r: r["seq"])
    return rows


# ---- the same view, one span at a time: boundaries from metadata, text only where it is narrated ----
def _q(s: str) -> str:
    """A SQL string literal — a session id goes into a filter."""
    return "'" + s.replace("'", "''") + "'"


RANGE_CLAUSES = 32          # seq ranges per `raw` query — keeps one filter expression a sane size.


def _build_bounds(seqs: list[int], starts: list[dict]) -> list[dict]:
    """Build exchange spans [{first_seq, last_seq, ts}] from sorted raw seqs and sorted start rows."""
    out: list[dict] = []
    for n, r in enumerate(starts):
        nxt = starts[n + 1]["seq"] if n + 1 < len(starts) else None
        end = (bisect.bisect_left(seqs, nxt) if nxt is not None else len(seqs)) - 1
        out.append({"first_seq": r["seq"], "last_seq": seqs[end], "ts": r.get("ts") or ""})
    return out


def _anchor_bounds(seqs: list[int], starts: list[dict], beat_spans: dict[int, tuple[int, int]] | None) -> list[dict]:
    """Align exchange bounds with already-narrated beat spans when historical start rows shifted.

    Beats are append-only by 0-based position and each records the `(first_seq, last_seq)` raw span it
    was narrated from. When historical rows inside `0..narrated_to` are reclassified (for example,
    `<task-notification>` rows flipped from `user:message` to `system:task_notification`), a fresh
    count of starts from seq 0 shrinks below the existing beat count, colliding new exchanges onto
    already-built positions and freezing narration.

    When `beat_spans` is already aligned (`max_pos < len(plain)` and `plain[max_pos].first_seq` matches
    the last existing beat's `first_seq`), this returns the plain bounds unchanged. Otherwise, positions
    `0..max_pos` stay anchored to their recorded spans, the last existing beat extends across any
    trailing non-start rows before the next new exchange, and every start strictly after `narrated_to`
    appends cleanly at `max_pos + 1, max_pos + 2, ...`.
    """
    plain = _build_bounds(seqs, starts)
    if not beat_spans:
        return plain
    max_pos = max(beat_spans)
    last_first, _last_end = beat_spans[max_pos]
    narrated_to = max(ls for _, ls in beat_spans.values())
    if max_pos < len(plain) and plain[max_pos]["first_seq"] == last_first:
        return plain

    ts_by_seq = {r["seq"]: (r.get("ts") or "") for r in starts}
    anchored: list[dict] = []
    for k in range(max_pos + 1):
        if k in beat_spans:
            fs, ls = beat_spans[k]
            anchored.append({"first_seq": fs, "last_seq": ls, "ts": ts_by_seq.get(fs, "")})
        else:
            prev_end = anchored[-1]["last_seq"] if anchored else -1
            next_k = next((j for j in range(k + 1, max_pos + 1) if j in beat_spans), None)
            next_first = beat_spans[next_k][0] if next_k is not None else prev_end + 1
            if k < len(plain) and prev_end < plain[k]["first_seq"] < next_first:
                anchored.append(plain[k])
            else:
                anchored.append({"first_seq": prev_end + 1, "last_seq": max(prev_end, next_first - 1), "ts": ""})

    new_starts = [r for r in starts if r["seq"] > narrated_to]
    if seqs:
        if new_starts:
            tail_idx = bisect.bisect_left(seqs, new_starts[0]["seq"]) - 1
            if tail_idx >= 0 and seqs[tail_idx] > anchored[max_pos]["last_seq"]:
                anchored[max_pos]["last_seq"] = seqs[tail_idx]
        elif seqs[-1] > anchored[max_pos]["last_seq"]:
            anchored[max_pos]["last_seq"] = seqs[-1]

    anchored.extend(_build_bounds(seqs, new_starts))
    return anchored


def _fetch_bounds_inputs(db, session: str, stats: dict | None = None) -> tuple[list[int], list[dict]]:
    t = db.open_table("raw")
    where = f"session = {_q(session)}"
    seqs = sorted(r["seq"] for r in t.search().where(where)
                  .select(["seq"]).limit(2_000_000).to_arrow().to_pylist())
    cand = (t.search().where(f"{where} AND ((role = 'user' AND kind = 'message') OR (role = 'mail' AND kind = 'mail'))")
            .select(["seq", "ts", "text"]).limit(2_000_000).to_arrow().to_pylist())
    if stats is not None:
        stats["seq_rows"], stats["start_rows"] = len(seqs), len(cand)
    starts = sorted((r for r in cand if (r.get("text") or "").strip()), key=lambda r: r["seq"])
    return seqs, starts


def _session_bounds(db, session: str, stats: dict | None = None,
                    beat_spans: dict[int, tuple[int, int]] | None = None) -> list[dict]:
    """Every exchange's raw-row span and its starting turn's clock, in order: [{first_seq, last_seq, ts}].

    The same boundaries `_exchanges` draws — a user-message or agent-mail turn with text starts one,
    the following rows attach until the next — established WITHOUT rendering anything, so `len()` of
    this is N and a pass that narrates nothing stops here. When `beat_spans` is given and historical
    start rows have drifted, already-built positions stay anchored to their recorded spans and new
    exchanges past `narrated_to` append monotonically after them.
    """
    seqs, starts = _fetch_bounds_inputs(db, session, stats)
    return _anchor_bounds(seqs, starts, beat_spans)


class Exchanges:
    """A session's exchanges by index — the same dicts `_exchanges` returns, built one span at a time.

    Indexing and `len()` are all a caller ever used the old list for, and the two cost very different
    things: `len()` is the exchange COUNT, settled by `_session_bounds` from metadata; `self[i]` is
    rendered TEXT, which needs exactly that exchange's raw rows and nothing else. `_render` groups rows
    per exchange already, and `_squash` works a message at a time, so a span rendered on its own is
    byte-identical to the same span rendered inside a whole-session pass.

    `load(indices)` fetches a batch in one query per 32 contiguous runs — the forward pass calls it once
    with everything the pass will ground from, so the walk itself touches the store no further. A miss
    still fetches, so this is batching, not the correctness rule. Thread-safe: the scheduler builds up
    to `concurrency` blocks at once.

    `rows_read` is the raw rows whose TEXT this view pulled for narration — zero for a pass that narrates
    nothing. `bounds_cost` is what settling the boundaries cost on top of that (see `_session_bounds`).
    """

    def __init__(self, db, session: str, tools: bool,
                 beat_spans: dict[int, tuple[int, int]] | None = None) -> None:
        self.db, self.session, self.tools = db, session, tools
        self.bounds_cost: dict = {}        # {seq_rows, start_rows} — what the COUNT cost (see above)
        self._seqs, self._starts = _fetch_bounds_inputs(db, session, self.bounds_cost)
        self.bounds = _anchor_bounds(self._seqs, self._starts, beat_spans)
        self.rows_read = 0                 # raw rows of TEXT pulled for NARRATION (the content cost)
        self.queries = 0                   # how many `raw` range queries that took
        self._cache: dict[int, dict] = {}
        self._lock = threading.Lock()

    def reanchor(self, beat_spans: dict[int, tuple[int, int]]) -> bool:
        """Re-align `self.bounds` against full existing `beat_spans` without re-querying `raw`.

        Returns True when the bounds changed (historical turn-boundary drift detected)."""
        anchored = _anchor_bounds(self._seqs, self._starts, beat_spans)
        if anchored == self.bounds:
            return False
        with self._lock:
            self.bounds = anchored
            self._cache.clear()
        return True

    def __len__(self) -> int:
        return len(self.bounds)

    def __getitem__(self, i: int) -> dict:
        if i not in self._cache:
            self.load([i])
        return self._cache[i]

    def load(self, indices) -> None:
        """Render these exchanges into memory, batched. Already-loaded indices cost nothing."""
        with self._lock:
            want = sorted({i for i in indices if i not in self._cache})
            if not want:
                return
            runs: list[list[int]] = []                     # contiguous index runs -> one seq range each
            for i in want:
                if runs and i == runs[-1][1] + 1:
                    runs[-1][1] = i
                else:
                    runs.append([i, i])
            rows: list[dict] = []
            for c in range(0, len(runs), RANGE_CLAUSES):
                spans = " OR ".join(
                    f"(seq >= {self.bounds[a]['first_seq']} AND seq <= {self.bounds[b]['last_seq']})"
                    for a, b in runs[c:c + RANGE_CLAUSES])
                got = (self.db.open_table("raw").search()
                       .where(f"session = {_q(self.session)} AND ({spans})")
                       .select(["seq", "role", "kind", "text"])
                       .limit(2_000_000).to_arrow().to_pylist())
                self.queries += 1
                self.rows_read += len(got)
                rows.extend(got)
            rows.sort(key=lambda r: r["seq"])              # the order `_session_rows` handed `_exchanges`
            seqs = [r["seq"] for r in rows]
            for i in want:
                b = self.bounds[i]
                lo = bisect.bisect_left(seqs, b["first_seq"])
                hi = bisect.bisect_right(seqs, b["last_seq"])
                cuts: list = []
                self._cache[i] = {"first_seq": b["first_seq"], "last_seq": b["last_seq"],
                                  "ts": b["ts"], "text": _render(rows[lo:hi], self.tools, cuts),
                                  "squashed": cuts}
