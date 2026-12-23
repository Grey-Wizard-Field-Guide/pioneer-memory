"""Arguments, human output, exit codes, and a log line. No cursor rules."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import sys
from pathlib import Path

from . import _format as answers, capture, hooks, listed, naming, service, state
from ._runner import run
from .hosts import _load
from .models import FIXED_LABELS, Cursor, agent_label, open_agent_label
from .post import _Result


def _format(result: _Result) -> str:
    slices = sum(bool(a.received) for a in result.accepted)
    suffix = f"cursor {result.cursor.count} {result.cursor.hash[:8]}; {slices} slices"
    if not result.accepted:
        return f"nothing new; {suffix}"
    if result.reset_reason:
        count = sum(a.received for a in result.accepted)
        return f"{result.reset_reason}; cut to 0 and resent {count} messages; {suffix}"
    pieces = []
    for answer in result.accepted:
        if answer.received:
            pieces.append(f"posted {answer.received} messages from {answer.from_}")
        else:
            pieces.append(f"cut to {answer.count}")
    return "; ".join(pieces + [suffix])


def _label(value: str) -> str:
    try:
        return agent_label(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _host_argument() -> dict:
    """`dt post --host` as DT_FLAG_OPEN_AGENT_LABEL sets it (models.agent_label): off, today's fixed choices."""
    if not open_agent_label():
        return dict(choices=FIXED_LABELS)
    return dict(type=_label, metavar="AGENT",
                help="claude-code, codex, or any agent whose chat is a Gateway spool (pioneer, antigravity, ...)")


def _check_list_commands(commands, syncing) -> None:
    """DT_FLAG_BEHIND_LIST's one seam (listed.py): `dt behind` and `dt sync --pieces`. Off, neither exists."""
    if not listed.on():
        return
    listing = commands.add_parser("behind", help="the pieces the store lacks among the listed conversations")
    listing.add_argument("list", nargs="?", default="-", metavar="FILE",
                         help='{"conversations": [{"host", "path"}, ...]}; - (the default) reads stdin')
    syncing.add_argument("--pieces", metavar="FILE",
                         help="send these pieces (dt behind's answer, or part of its list); - reads stdin")


def _id_name_commands(commands) -> None:
    """DT_FLAG_PUBLIC_ID_NAME's one seam (naming.py): `dt id` and `dt name`. Off, neither exists."""
    if not naming.on():
        return
    dash = ("Ids and paths may start with '-' (a Claude store id does: -tmp-...__<uuid>): pass values with '=' "
            "(--session=<id>, --host=<label>, --name=<name>), and a path after '--' (dt id --host=<label> -- <path>).")
    identifying = commands.add_parser("id", help="the id the client gives a file", epilog=dash)
    identifying.add_argument("--host", required=True, type=_label, metavar="AGENT")
    identifying.add_argument("path", type=Path, help="the file; after '--' when it starts with '-'")
    naming_ = commands.add_parser("name", help="give a chat a name", epilog=dash)
    naming_.add_argument("--name", required=True, help="the name; as --name=<name> when it starts with '-'")
    naming_.add_argument("--session", help="the chat's store id; pass it as --session=<id> (an id may start with '-')")
    naming_.add_argument("--host", type=_label, metavar="AGENT", help="with PATH: the agent's own file")
    naming_.add_argument("path", type=Path, nargs="?", help="the agent's own file; after '--' when it starts with '-'")


def _id_or_name(parser, args) -> int:
    """`dt id` and `dt name` (DT_FLAG_PUBLIC_ID_NAME): one JSON object on stdout. `id` writes nothing, not even
    the log."""
    if args.command == "id":
        try:
            print(json.dumps({"id": naming.file_id(args.host, args.path), "host": args.host, "path": str(args.path)}))
            return 0
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"no id: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
    if (args.session is None) == (args.host is None or args.path is None) or (args.session and (args.host or args.path)):
        parser.error("name takes --session <id>, or --host <label> and a path")
    try:
        answer = naming.name(args.name, session=args.session, host=args.host, path=args.path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        answer = {"ok": False, "id": args.session or "", "count": None, "error": f"{type(exc).__name__}: {exc}"}
    output = json.dumps(answer)
    print(output)
    try:
        state.log("name", args.host or "", answer["id"], output)
    except OSError as exc:
        print(f"cannot write state log: {exc}", file=sys.stderr)
    return 0 if answer["ok"] else 1


class _Done(Exception):
    """The post was handled whole; skip the single-transcript path."""


def _main(argv: list[str], hook_context: dict | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dt")
    commands = parser.add_subparsers(dest="command", required=True)
    posting = commands.add_parser("post")
    posting.add_argument("--host", required=True, **_host_argument())
    posting.add_argument("transcript", type=Path, nargs="?")
    posting.add_argument("--from-event", action="store_true")
    posting.add_argument("--session")
    querying = commands.add_parser("cursor")
    querying.add_argument("session")
    searching = commands.add_parser("search")
    searching.add_argument("question")
    searching.add_argument("--scope", choices=("tiles", "points", "both"), default="both")
    searching.add_argument("--k", type=int, default=10)
    expressing = commands.add_parser("express")
    expressing.add_argument("session")
    expressing.add_argument("--budget", type=int, default=3000)
    expressing.add_argument("--focus", choices=("recent", "uniform"), default="recent")
    checking = commands.add_parser("check")          # B4 D2: once per session start
    checking.add_argument("--host", default="", choices=("", "claude-code", "codex"))
    checking.add_argument("--from-event", action="store_true")
    checking.add_argument("--no-sync", action="store_true")
    syncing = commands.add_parser("sync")            # B4 D2: sends what the last check listed
    commands.add_parser("mcp")
    hook_command = commands.add_parser("hooks")
    hook_actions = hook_command.add_subparsers(dest="action", required=True)
    install = hook_actions.add_parser("install")
    install.add_argument("--host", required=True, choices=("claude-code", "codex"))
    install.add_argument("--check", action="store_true")
    install.add_argument("--settings", type=Path)
    install.add_argument("--mcp-config", type=Path)
    _check_list_commands(commands, syncing)
    _id_name_commands(commands)
    args = parser.parse_args(argv)
    if args.command in ("id", "name"):
        return _id_or_name(parser, args)
    if args.command == "post" and (args.from_event == (args.transcript is not None)):
        parser.error("post requires either a transcript or --from-event, not both")
    if args.command == "hooks":
        print(hooks.registration(args.host))
        if not args.check:
            return 0
        if args.settings is None or args.mcp_config is None:
            print("--check requires --settings and --mcp-config paths", file=sys.stderr)
            return 1
        try:
            return 0 if hooks.check(args.host, args.settings, args.mcp_config) else 1
        except (OSError, ValueError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
    if args.command == "mcp":
        from .server import run as run_server
        run_server()
        return 0
    host = getattr(args, "host", "")
    session = getattr(args, "session", None) or ""
    code = 0
    try:
        if args.command == "post":
            if hook_context is not None:
                hook_context.update(host=host, session=session)
            try:
                transcript = args.transcript
                if args.from_event:
                    event = json.load(sys.stdin)
                    if hook_context is not None and isinstance(event, dict):
                        hook_context.update(session=args.session or "",
                                            event=event.get("hook_event_name", ""),
                                            transcript=event.get("transcript_path"))
                    transcript = hooks._event(event)
                    if host == "claude-code" and transcript.suffix != ".jsonl":
                        # a message naming a side file (or anything not a transcript): the session it is in
                        # goes whole, found on disk (B4 D1)
                        output = "\n".join(capture.on_turn(host, transcript))
                        raise _Done
                rows, envelope, guardian = _load(host, transcript, args.session)
                session = envelope["session"]
                if hook_context is not None:
                    hook_context["session"] = session
            except _Done:
                rows = None
            except (OSError, ValueError, KeyError, TypeError) as exc:
                code = 2
                if args.from_event and transcript is not None and host in ("claude-code", "codex"):
                    # the named file cannot be read (being written, or corrupt): recorded, and the rest of
                    # its session still goes (B4 D1)
                    capture.record(capture.disk.Piece(host, transcript), str(transcript), "", "failed",
                                   f"{type(exc).__name__}: {exc}")
                    others = capture.on_turn(host, transcript, skip=transcript)
                    raise ValueError(f"cannot read transcript: {exc}" + ("\n" + "\n".join(others) if others else "")) from exc
                raise ValueError(f"cannot read transcript: {exc}") from exc
            if rows is None:
                pass
            elif guardian:
                output = "guardian thread; not a session; nothing posted"
            else:
                signature = None
                if transcript.is_file():
                    st = transcript.stat()
                    signature = [st.st_size, st.st_mtime_ns]
                if not args.from_event:
                    output = _format(run(rows, envelope, signature=signature))
                else:
                    piece = capture.disk.Piece(host, transcript)
                    try:
                        output = _format(run(rows, envelope, signature=signature))
                        capture.record(piece, envelope["session"], envelope.get("kind", ""),
                                       "sent" if "posted" in output else "held", output)
                    except service.Diverged as exc:
                        # B4 D4: the store keeps what it holds; the rest of the session still goes
                        output = f"differs: {exc.message}"
                        capture.record(piece, envelope["session"], envelope.get("kind", ""), "differs", exc.message)
                if args.from_event and host in ("claude-code", "codex"):
                    # B4 D1: the whole session the message names, found on disk — its transcript, every
                    # child, its side files — whatever the store is behind on. The message is not trusted
                    # to name the right file, or all of them.
                    others = [line for line in capture.on_turn(host, transcript, skip=transcript)]
                    if others:
                        output += "\n" + "\n".join(others)
        elif args.command == "check":
            if args.from_event:
                sys.stdin.read()            # the message is not used: the check reads the disk
            report = capture.check(args.host, start_sync=not args.no_sync)
            output = json.dumps({k: v for k, v in report.items() if k != "warning"})
            if report["warning"]:
                output = json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart",
                                                            "additionalContext": report["warning"]}}) \
                    if args.from_event else report["warning"] + "\n" + output
        elif args.command == "behind":
            report = listed.check_from(args.list)
            output = json.dumps(report)
            if report["warning"]:
                output = report["warning"] + "\n" + output     # as `dt check` writes it
        elif args.command == "sync" and getattr(args, "pieces", None) is not None:
            output = json.dumps(listed.sync_from(args.pieces))
        elif args.command == "sync":
            output = json.dumps(capture.sync())
        elif args.command == "search":
            answers._search_args(args.scope, args.k)
            output = answers.search(service.search(args.question, args.scope, args.k))
        elif args.command == "express":
            answers._express_args(args.budget, args.focus)
            output = answers.express(service.express(session, args.budget, args.focus))
        else:
            current = service.cursor(session)
            kept = state.read(session)
            output = f"service  {current.count}  {current.hash}\n"
            output += (f"kept     {kept['count']}  {kept['hash']}" if kept else "kept     absent")
    except service.CursorMismatch as exc:
        remote = Cursor.model_validate(exc.detail["service_cursor"])
        local = exc.client_cursor
        output = (f"{exc.message}\nservice  {remote.count}  {remote.hash}\n"
                  f"plugin   {local.count}  {local.hash}")
        code = 1
    except service.Invalid as exc:
        output = exc.message + "\n" + "\n".join(str(reason) for reason in exc.detail.get("reasons", []))
        code = 1
    except (service.ServiceError, OSError, ValueError, KeyError, TypeError) as exc:
        output = str(exc)
        code = code or 1
    print(output, file=sys.stderr if code else sys.stdout)
    if hook_context is None:
        try:
            state.log(args.command, host, session, output)
        except OSError as exc:
            print(f"cannot write state log: {exc}", file=sys.stderr)
            code = code or 1
    return code


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    options = arguments[:arguments.index("--")] if "--" in arguments else arguments
    if options and options[0] == "check" and "--from-event" in options:
        # B4 D2 under a SessionStart hook: the only output is the warning, as the hosts read it; any
        # failure is logged and the session starts as normal.
        captured = io.StringIO()
        with redirect_stdout(captured), redirect_stderr(captured):
            try:
                code = _main(arguments, {})
            except BaseException as exc:
                code = getattr(exc, "code", 1)
                print(f"{type(exc).__name__}: {exc}")
        text = captured.getvalue().strip()
        if code == 0 and text.startswith('{"hookSpecificOutput"'):
            print(text)
        try:
            state.log("check", "", "", f"exit={code}; {text[:2000]}")
        except BaseException:
            pass
        return 0
    if not options or options[0] != "post" or not any(a == "--from-event" or a.startswith("--from-event=") for a in options):
        return _main(arguments)
    host = next((a.split("=", 1)[1] for a in options if a.startswith("--host=")), "")
    if "--host" in options and options.index("--host") + 1 < len(options):
        host = options[options.index("--host") + 1]
    context = {"host": host, "session": "", "event": "", "transcript": None}
    # Capture even argparse help/errors and unexpected dependency output. No hook
    # outcome is allowed onto either host-facing stream, including a log failure.
    captured = io.StringIO()
    code = 1
    with redirect_stdout(captured), redirect_stderr(captured):
        try:
            code = _main(arguments, context)
        except BaseException as exc:
            code = getattr(exc, "code", 1)
            print(f"{type(exc).__name__}: {exc}")
        finally:
            outcome = (f"event={context['event']!r} transcript={context['transcript']!r}; "
                       f"exit={code}; {captured.getvalue().strip()}")
            try:
                state.log("post", context["host"], context["session"], outcome)
            except BaseException:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
