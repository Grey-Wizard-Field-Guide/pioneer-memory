"""policy.py — what the memory has DECIDED about each conversation, and how far it has got.

    uv run --with lancedb==0.37.1 python policy.py report          # the table
    uv run --with lancedb==0.37.1 python policy.py why <session>   # one session's class and reason
    python3 policy.py verdict < facts.jsonl                         # the class of each fact row, no store

`verdict` is the external classifier entry point: the service's queue
asks it before any narrate, summarize or read is enqueued or started, and the hourly cycle asks it
through `classify` before it narrates or reads. One fact row per line in, one answer per line out;
the standard library only, so asking costs a Python start and nothing else.

The decisions live in `decisions.toml` beside this file, in prose a person reads. This module is the
only thing that applies them, so there is one answer to "why is this session not distilled" and it is
the same answer on the dashboard, in the hourly record and at this command line.

**Why this exists.** `corpus()` used to report distilled sessions against every row in the store —
753 of 5,607 — and the dashboard printed the remainder as "raw text nothing has read yet". Four
fifths of that remainder was agent transcripts excluded on purpose. A total cannot tell a decision
from a failure, so it reported the decisions as failures, and it did it every hour to anyone reading.

The rule this replaces it with: **coverage is computed against the classes we decided to distil, and
every other class is still printed, with the reason beside it.** The excluded are not filtered away. A
session the system will never touch is a thing it should be able to say out loud, along with why.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tomllib

HERE = pathlib.Path(__file__).resolve().parent
DECISIONS = HERE / "decisions.toml"

# The gap is reported in these bands, not as one number. A hundred short sessions and a hundred long
# ones are not the same debt, and the unchosen size floor in the data is only visible banded.
BANDS = ((1, 4), (5, 9), (10, 39), (40, 99), (100, 10**9))


def load(path: pathlib.Path = DECISIONS) -> list[dict]:
    classes = tomllib.loads(path.read_text())["class"]
    for c in classes:
        m = c.get("match", {})
        c["match"] = m if isinstance(m, list) else [m]      # a list of tables means ANY
        c["reason"] = " ".join(c.get("reason", "").split())
        c.setdefault("summary", c["reason"].split(". ")[0])
    return classes


def messages(row: dict) -> int:
    try:
        return int(row.get("messages") or 0)
    except (TypeError, ValueError):
        return 0


def matches(row: dict, m: dict) -> bool:
    """Every key must hold. Unknown keys fail closed: a typo in decisions.toml must not silently
    widen a class to everything."""
    for k, v in m.items():
        if k == "source":
            if (row.get("source") or "") != v:
                return False
        elif k == "is_subagent":
            if (str(row.get("is_subagent")).lower() == "true") != bool(v):
                return False
        elif k == "title_starts":
            if not (row.get("title") or "").startswith(v):
                return False
        elif k == "messages_lt":
            if not messages(row) < v:
                return False
        elif k == "messages_gte":
            if not messages(row) >= v:
                return False
        elif k == "turns_lt":
            if "turns" not in row:          # unanswerable -> no match, never a silent yes
                return False
            if not int(row.get("turns") or 0) < v:
                return False
        elif k == "replies_lt":
            if "replies" not in row:        # unanswerable -> no match, never a silent yes
                return False
            if not int(row.get("replies") or 0) < v:
                return False
        elif k == "kind":
            # What the piece is, as the capture plugin labels it: `sub-agent`, `side-file`, … A row
            # with no kind cannot match (an older post, or a store from before the column existed).
            if (row.get("kind") or "") != v:
                return False
        elif k == "entrypoint":
            # The client entrypoint that wrote the session (`cli`, `sdk-py`, `sdk-cli`, …). A row
            # that does not carry one cannot match.
            if (row.get("entrypoint") or "") != v:
                return False
        else:
            return False
    return True


def classify(row: dict, classes: list[dict]) -> dict:
    for c in classes:
        if any(matches(row, m) for m in c["match"]):
            return c
    return {"name": "unmatched", "verdict": "exclude", "match": [{}],
            "summary": "No class in decisions.toml matched — a hole in the file, not a property of "
                       "the session.",
            "reason": "No class in decisions.toml matched. The file is meant to be exhaustive, so "
                      "this is a hole in it, not a property of the session."}


def survey(rows: list[dict], distilled: set[str], classes: list[dict] | None = None) -> dict:
    """Every session placed, counted against its own decision. Never one ratio over everything."""
    classes = classes or load()
    needs_turns = any(("turns_lt" in m or "replies_lt" in m) for c in classes for m in c["match"])
    if needs_turns and rows and ("turns" not in rows[0] or "replies" not in rows[0]):
        raise ValueError(
            "decisions.toml has a class matching on `turns`, but these rows carry none. "
            "Pass them through policy.with_turns(db, rows) first — a row that cannot answer a "
            "match is not a row the class is silent about.")
    out: dict = {"classes": [], "coverage": {}, "against_decision": []}
    by: dict[str, list[dict]] = {c["name"]: [] for c in classes}
    verdicts = {c["name"]: c for c in classes}

    for r in rows:
        c = classify(r, classes)
        by.setdefault(c["name"], []).append(r)
        verdicts.setdefault(c["name"], c)

    elig = done = 0
    for name, g in by.items():
        if not g:
            continue
        c = verdicts[name]
        d = [r for r in g if r["session"] in distilled]
        n = [r for r in g if r["session"] not in distilled]
        entry = {
            "name": name,
            "verdict": c["verdict"],
            "reason": c["reason"],
            "summary": c.get("summary", ""),
            "decided": c.get("decided", ""),
            "sessions": len(g),
            "distilled": len(d),
            "remaining": len(n),
            "messages": sum(messages(r) for r in g),
        }
        if c["verdict"] == "distil":
            elig += len(g)
            done += len(d)
            # Banded, so the shape of what is missing is legible instead of averaged away.
            entry["bands"] = [
                {"from": lo, "to": (None if hi > 10**8 else hi),
                 "distilled": sum(1 for r in d if lo <= messages(r) <= hi),
                 "remaining": sum(1 for r in n if lo <= messages(r) <= hi)}
                for lo, hi in BANDS]
        if c["verdict"] == "exclude" and d:
            # Distilled anyway. The decision says no and the store says yes; both get printed.
            out["against_decision"].append(
                {"class": name, "sessions": len(d),
                 "note": f"{len(d)} sessions in an excluded class have been distilled anyway — the "
                         f"decision and the store disagree, and neither is silently right."})
        out["classes"].append(entry)

    order = {"distil": 0, "undecided": 1, "exclude": 2}
    out["classes"].sort(key=lambda e: (order.get(e["verdict"], 3), -e["sessions"]))
    out["coverage"] = {
        "eligible": elig, "distilled": done, "remaining": elig - done,
        "pct": (100.0 * done / elig) if elig else 0.0,
        "basis": "the classes decisions.toml marks `distil`; every other class is counted "
                 "separately and is not in this denominator",
    }
    out["totals"] = {"sessions": len(rows),
                     "excluded": sum(e["sessions"] for e in out["classes"] if e["verdict"] == "exclude"),
                     "undecided": sum(e["sessions"] for e in out["classes"] if e["verdict"] == "undecided")}
    # `undecided` prints only when something is. Nothing can be while the last class in the file
    # catches what is left, so printing a permanent zero was furniture.
    return out


#: The `session_stats` columns the classifier reads; `kind` and `parent` only where the table has them
#: (older tables gain them when the service migrates on startup).
STATS_COLUMNS = ["session", "source", "title", "is_subagent", "messages"]


def stats_columns(db) -> list[str]:
    have = set(db.open_table("session_stats").schema.names)
    return STATS_COLUMNS + [c for c in ("kind", "parent", "turns", "replies") if c in have]


def with_turns(db, rows: list[dict], *, only_these: bool = False) -> list[dict]:
    """Add `turns`: how many rows of a session are someone actually speaking; and `replies`: how
    many of them are the assistant's. A session with no reply had no completed turn — nothing was
    said, whatever the person typed into it.

    `session_stats.messages` counts every raw row, including the client's own bookkeeping — progress,
    result, file-history-snapshot, injected_context, last-prompt, permission-mode — so it reads "1
    message" for a lone file-history snapshot with nothing said in it. Whether a session contains a
    conversation is a different question from how long it is, and only this answers it.

    The save keeps both counts on the session record: a row that carries them
    is taken as it is, and `raw` is scanned only for the rows that do not (a record from before the counts,
    or a cut), and then only for those sessions."""
    import collections
    lacking = [r for r in rows if r.get("turns") is None or r.get("replies") is None]
    if not lacking:
        return rows
    spoken: collections.Counter = collections.Counter()
    replies: collections.Counter = collections.Counter()
    where = "role IN ('user', 'mail', 'assistant')"
    if only_these or len(lacking) < len(rows):     # count those sessions' rows, not the whole table's
        where += " AND session IN (" + ", ".join(
            "'" + r["session"].replace("'", "''") + "'" for r in lacking) + ")"
    for r in (db.open_table("raw").search().where(where)
              .select(["session", "role"]).limit(3000000).to_list()):
        spoken[r["session"]] += 1
        if r["role"] == "assistant":
            replies[r["session"]] += 1
    for r in lacking:
        r["turns"] = spoken.get(r["session"], 0)
        r["replies"] = replies.get(r["session"], 0)
    return rows


def verdicts(lines, classes: list[dict] | None = None) -> list[dict]:
    """Each fact row's class: what `policy.py verdict` answers, one per line of JSON.

    A fact row is a `session_stats` row with `turns` and `replies` beside it (the service counts them
    from `raw`), plus `entrypoint` once the store records it. The answer names the class and its
    verdict; `distil` is the only verdict that lets a session be narrated, summarised, titled or read."""
    classes = classes or load()
    out = []
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        c = classify(row, classes)
        out.append({"session": row.get("session", ""), "class": c["name"], "verdict": c["verdict"]})
    return out


def distilled_sessions(db) -> set[str]:
    """Sessions that actually have beats — not sessions that have a `digest_run` row.

    A run row is a claim that a narration was started, not evidence that one produced anything. 15
    agent runs carried a row with no beats and no tiles under it, and counting rows reported them as
    distilled: the decision said exclude, the count said done, and the conflict line on the dashboard
    blamed the decision. Beats are the product, so beats are the measure."""
    return {r["session"] for r in
            db.open_table("session_cache").search().select(["session"]).limit(2000000).to_list()}


def from_store(db) -> dict:
    rows = db.open_table("session_stats").search().select(
        stats_columns(db)).limit(200000).to_list()
    return survey(with_turns(db, rows), distilled_sessions(db))


def wrap(text: str, width: int = 92, indent: str = "     ") -> str:
    import textwrap
    return textwrap.fill(text, width, initial_indent=indent, subsequent_indent=indent)


def show(s: dict) -> None:
    cov = s["coverage"]
    print(f"\ncoverage  {cov['pct']:.0f}%   {cov['distilled']:,} of {cov['eligible']:,} sessions we "
          f"decided to distil   ({cov['remaining']:,} to go)")
    und = s["totals"]["undecided"]
    print(f"          {s['totals']['excluded']:,} excluded by decision · "
          + (f"{und:,} undecided · " if und else "")
          + f"{s['totals']['sessions']:,} in the store\n")
    for e in s["classes"]:
        head = f"{e['verdict'].upper():10s} {e['name']:18s} {e['sessions']:>6,} sessions"
        if e["verdict"] == "distil":
            pct = 100.0 * e["distilled"] / max(e["sessions"], 1)
            head += f"   {pct:.0f}%  {e['distilled']:,} distilled, {e['remaining']:,} remaining"
        elif e["distilled"]:
            head += f"   ({e['distilled']:,} distilled anyway)"
        print(head)
        print(wrap(e["reason"]))
        for b in e.get("bands", []):
            if not (b["distilled"] or b["remaining"]):
                continue
            span = f"{b['from']}-{b['to']}" if b["to"] else f"{b['from']}+"
            print(f"       {span:>8} messages   {b['distilled']:>5,} distilled   "
                  f"{b['remaining']:>5,} remaining")
        print()
    for d in s["against_decision"]:
        print(f"AGAINST THE DECISION  {d['class']}: {d['note']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["report", "why", "classes", "verdict"])
    ap.add_argument("session", nargs="?")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    if a.cmd == "verdict":
        for v in verdicts(sys.stdin):
            print(json.dumps(v), flush=True)
        return

    if a.cmd == "classes":
        for c in load():
            m = c["match"] if c["match"] != [{}] else "(everything left)"
            print(f"{c['verdict'].upper():10s} {c['name']:18s} {m}")
            print(wrap(c["reason"]))
        return

    import store
    db = store.connect()

    if a.cmd == "why":
        rows = db.open_table("session_stats").search().where(
            f"session = '{a.session}'").limit(1).to_list()
        if not rows:
            sys.exit(f"no session {a.session!r} in session_stats")
        r = rows[0]
        roles = [x["role"] for x in db.open_table("raw").search().where(
            f"session = '{a.session}' AND role IN ('user', 'mail', 'assistant')").select(["role"])
            .limit(10**7).to_list()]
        r["turns"], r["replies"] = len(roles), roles.count("assistant")
        c = classify(r, load())
        runs = db.open_table("digest_run").search().where(
            f"session = '{a.session}'").limit(1).to_list()
        print(f"\n{r['session']}\n  source {r.get('source')}  subagent {r.get('is_subagent')}  "
              f"{messages(r)} messages  {r['turns']} turns  {r['replies']} replies")
        print(f"  class   {c['name']}  ->  {c['verdict'].upper()}")
        print(f"  state   {'distilled' if runs else 'not distilled'}")
        print(wrap(c["reason"], indent="  "))
        return

    s = from_store(db)
    print(json.dumps(s, indent=1)) if a.json else show(s)


if __name__ == "__main__":
    main()
