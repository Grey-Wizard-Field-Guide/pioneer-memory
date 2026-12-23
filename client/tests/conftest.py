import json
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _no_real_settings(monkeypatch, tmp_path):
    """B4 D5: no test reads this machine's settings file or writes its records folder."""
    monkeypatch.setenv("DT_CONFIG", str(tmp_path / "no-config.toml"))
    monkeypatch.setenv("DT_STATE_DIR", str(tmp_path / "no-state"))


@pytest.fixture
def log(tmp_path):
    def write(events):
        path = tmp_path / "transcript.jsonl"
        path.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in events), encoding="utf-8")
        return path
    return write


@pytest.fixture
def parity():
    def check(host, reader):
        root = Path(__file__).resolve().parents[1] / "brief"
        transcript_dir = root / "transcripts" / host
        if not transcript_dir.is_dir():
            pytest.skip(f"private capture parity fixtures not present ({host})")
        samples = list(transcript_dir.rglob("*.json*"))
        assert len(samples) == 1
        actual = [r.model_dump() for r in reader(samples[0])]
        expected = json.loads((root / "reference" / f"{host}-rows.json").read_text(encoding="utf-8"))
        if isinstance(expected, dict):
            expected = expected["rows"]
        first = next((i for i in range(max(len(actual), len(expected)))
                      if (actual[i] if i < len(actual) else None) !=
                         (expected[i] if i < len(expected) else None)), None)
        a = actual[first] if first is not None and first < len(actual) else None
        e = expected[first] if first is not None and first < len(expected) else None
        assert actual == expected, (f"{host}: first differing row {first}; counts {len(actual)} vs {len(expected)}\n"
                                    f"actual: {a!r}\nreference: {e!r}")
    return check


def _standalone_mock_module():
    """Minimal self-contained mock Datalake handler used when `brief/tools/mock-service` is absent."""
    import hashlib
    import urllib.parse
    from http.server import BaseHTTPRequestHandler

    h0 = hashlib.sha256(b"").hexdigest()
    roles = {"user", "assistant", "tool", "system", "meta", "mail"}
    sessions: dict[str, list[dict]] = {}
    assets: dict[str, tuple[str, str, int]] = {}

    def _chain(rows):
        h = h0
        out = [h]
        for r in rows:
            h = hashlib.sha256((h + "\x1f" + r["role"] + "\x1f" + r["kind"] + "\x1f" + r["text"]).encode()).hexdigest()
            out.append(h)
        return out

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _send(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.startswith("/asset/"):
                a = assets.get(self.path[len("/asset/"):])
                return self._send(200, {"sha256": self.path[len("/asset/"):], "kind": a[0], "mime": a[1], "byte_len": a[2]}) if a else self._send(404, {"error": "not_found"})
            if self.path.startswith("/sessions/") and self.path.endswith("/cursor"):
                s = self.path[len("/sessions/"):-len("/cursor")]
                rows = sessions.get(s, [])
                return self._send(200, {"session": s, "count": len(rows), "hash": _chain(rows)[-1]})
            if self.path == "/health":
                return self._send(200, {"ok": True, "mock": True})
            self._send(404, {"error": "not_found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n)
            if self.path.startswith("/intake/asset"):
                kind = (urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get("kind") or [""])[0]
                if not kind or not raw:
                    return self._send(400, {"error": "invalid"})
                sha = hashlib.sha256(raw).hexdigest()
                new = sha not in assets
                assets[sha] = (kind, self.headers.get("Content-Type") or "application/octet-stream", len(raw))
                return self._send(201 if new else 200, {"sha256": sha, "kind": kind, "mime": assets[sha][1], "byte_len": len(raw), "new": new})
            body = json.loads(raw or b"{}")
            if self.path != "/intake/session":
                return self._send(404, {"error": "not_found"})
            s = body.get("session", "")
            cur = body.get("cursor") or {}
            frm = body.get("from")
            msgs = body.get("messages") or []
            after = body.get("after")
            rows = sessions.get(s, [])
            c = _chain(rows)
            reasons = []
            if not s or '"' in s:
                reasons.append("session id missing or carries a quote character")
            if not isinstance(frm, int) or frm < 0 or frm > len(rows):
                reasons.append("invalid from")
            for i, m in enumerate(msgs):
                if m.get("seq") != (frm or 0) + i or m.get("role") not in roles:
                    reasons.append("invalid message")
                    break
            if reasons:
                return self._send(400, {"error": "invalid", "detail": {"reasons": reasons}})
            if cur.get("count") != len(rows) or cur.get("hash") != c[-1]:
                return self._send(409, {"error": "cursor_mismatch", "detail": {"service_cursor": {"count": len(rows), "hash": c[-1]}}})
            new_rows = rows[:frm] + [{"seq": m["seq"], "role": m["role"], "kind": m["kind"], "text": m["text"], "ts": m.get("ts", "")} for m in msgs]
            nc = _chain(new_rows)
            if after != nc[-1]:
                return self._send(400, {"error": "invalid", "detail": {"reasons": ["after disagrees"]}})
            sessions[s] = new_rows
            self._send(202, {"session": s, "from": frm, "received": len(msgs), "count": len(new_rows), "hash": nc[-1], "job": f"job:mock{len(new_rows):06d}"})

    return {"SESSIONS": sessions, "H": _Handler}


@pytest.fixture
def mock(monkeypatch, tmp_path):
    """Run the supplied handler unchanged, adding only test controls/recording."""
    import io
    import runpy
    import threading
    from http.server import ThreadingHTTPServer
    from types import SimpleNamespace

    from dt import state

    root = Path(__file__).resolve().parents[1]
    mock_script = root / "brief/tools/mock-service"
    module = runpy.run_path(str(mock_script)) if mock_script.is_file() else _standalone_mock_module()
    control = SimpleNamespace(requests=[], faults=[], get_faults=[], tool_faults={}, sessions=module["SESSIONS"],
                              state_dir=tmp_path / "state")
    original = module["H"]

    class Handler(original):
        def do_GET(self):
            self.record = {"method": "GET", "path": self.path, "body": None}
            control.requests.append(self.record)
            if control.get_faults:
                return self._send(*control.get_faults.pop(0))
            super().do_GET()

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.record = {"method": "POST", "path": self.path, "body": None if self.path.startswith("/intake/asset?") else json.loads(raw), "raw": raw, "mime": self.headers.get("Content-Type")}
            control.requests.append(self.record)
            self.rfile = io.BytesIO(raw)
            if control.tool_faults.get(self.path):
                return self._send(*control.tool_faults[self.path].pop(0))
            if self.path == "/sessions/cursors":
                # B4 D2: the service's one read-only check, answered from the mock's own sessions
                asked = self.record["body"].get("sessions", [])
                counts = {s: len(control.sessions.get(s, [])) for s in asked}
                return self._send(200, {"asked": len(asked), "held": sum(1 for n in counts.values() if n),
                                        "counts": counts})
            if self.path == "/intake/session" and control.faults:
                fault = control.faults.pop(0)
                answer = fault(self.record["body"], control) if callable(fault) else fault
                if answer is not None:
                    return self._send(*answer)
            super().do_POST()

        def _send(self, status, body):
            self.record.update(status=status, answer=body)
            super()._send(status, body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    control.url = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    monkeypatch.setenv("DT_SERVICE", control.url)
    monkeypatch.setattr(state, "_DIRECTORY", control.state_dir)
    monkeypatch.setenv("DT_STATE_FOLDER", str(control.state_dir))   # B4 D5: a hook subprocess's records too
    try:
        yield control
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


@pytest.fixture
def spool(tmp_path):
    def write(messages, session="session"):
        path = tmp_path / "talk.spool.json"
        path.write_text(json.dumps({"id": session, "source": "pioneer", "title": "test talk", "project": "/recorded/project",
                                   "messages": [m.model_dump() if hasattr(m, "model_dump") else m for m in messages]},
                                  ensure_ascii=False), encoding="utf-8")
        return path
    return write


@pytest.fixture
def invoke(capsys):
    from dt.cli import main

    def call(*args):
        capsys.readouterr()
        code = main(list(map(str, args)))
        captured = capsys.readouterr()
        # The unchanged mock prints its own request lines concurrently.
        stdout = "\n".join(line for line in captured.out.splitlines()
                           if not line.startswith(("GET /", "POST /")))
        return code, stdout, captured.err
    return call
