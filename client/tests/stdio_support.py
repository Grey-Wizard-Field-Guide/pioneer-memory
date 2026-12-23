"""A bounded JSON-RPC client for the actual dt mcp subprocess."""
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading


class StdioClient:
    def __init__(self, cwd, environment=None):
        env = dict(os.environ) if environment is None else environment
        self.process = subprocess.Popen([str(Path(sys.executable).parent / "dt"), "mcp"],
                                        cwd=cwd, env=env, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.responses = queue.Queue()
        self.stderr = bytearray()
        self._next_id = 0
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._errors = threading.Thread(target=self._read_errors, daemon=True)
        self._reader.start()
        self._errors.start()

    def _read(self):
        for line in self.process.stdout:
            try:
                self.responses.put(json.loads(line))
            except (ValueError, UnicodeError) as exc:
                self.responses.put(AssertionError(f"non-protocol stdout: {line!r}: {exc}"))

    def _read_errors(self):
        self.stderr.extend(self.process.stderr.read())

    def send(self, value):
        self.process.stdin.write(json.dumps(value).encode() + b"\n")
        self.process.stdin.flush()

    def request(self, method, params=None):
        self._next_id += 1
        request = {"jsonrpc": "2.0", "id": self._next_id, "method": method}
        if params is not None:
            request["params"] = params
        self.send(request)
        response = self.responses.get(timeout=15)
        assert isinstance(response, dict), response
        assert response.get("id") == self._next_id, f"unexpected server-initiated message: {response}"
        return response

    def initialize(self, version="2026-07-28"):
        response = self.request("initialize", {"protocolVersion": version, "capabilities": {},
                                              "clientInfo": {"name": "dt-tests", "version": "1"}})
        assert "result" in response, response
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        return response["result"]

    def assert_silent(self, duration=0.2):
        assert self.process.poll() is None, self.stderr.decode(errors="replace")
        try:
            message = self.responses.get(timeout=duration)
        except queue.Empty:
            return
        raise AssertionError(f"unsolicited stdout: {message!r}")

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=5)
            raise AssertionError("MCP server did not stop when stdin closed")
        finally:
            self._reader.join(timeout=5)
            self._errors.join(timeout=5)
            self.process.stdout.close()
            self.process.stderr.close()
        assert self.process.returncode == 0, self.stderr.decode(errors="replace")
        assert self.responses.empty(), "unsolicited message while shutting down"
