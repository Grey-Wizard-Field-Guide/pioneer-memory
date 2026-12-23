"""Stateless HTTP calls to the one configured service. No retries."""
import os
from urllib.parse import quote

import httpx

from . import config
from ._wire import encode
from .models import Accepted, Cursor, Delta, Expressed, Searched, Stored


class ServiceError(Exception):
    """The service's error, message, and detail, without interpretation."""

    def __init__(self, error: str, message: str, detail: dict | None = None):
        super().__init__(message)
        self.error = error
        self.message = message
        self.detail = detail or {}


class CursorMismatch(ServiceError):
    client_cursor: Cursor | None = None


class Diverged(ServiceError):
    """The store holds rows this transcript no longer has, and this client never posted them (or
    cannot show it did). Nothing is sent: the store keeps what it holds."""


class Invalid(ServiceError):
    pass


class Unavailable(ServiceError):
    pass


def _call(method: str, path: str, body: dict | None = None, *, raw: bytes | None = None, mime: str = "application/json") -> dict:
    try:
        address = config.address()
    except ValueError as exc:
        raise ServiceError("configuration", str(exc)) from exc
    try:
        url = httpx.URL(address)
        if url.scheme not in ("http", "https") or not url.host or url.userinfo or url.query or url.fragment:
            raise ValueError("DT_SERVICE must be an HTTP(S) service address without credentials, query or fragment")
        with httpx.Client(timeout=30.0, trust_env=False, follow_redirects=False) as client:
            payload = raw if raw is not None else encode(body) if body is not None else None
            response = client.request(method, address + path, content=payload,
                                      headers={"Content-Type": mime} if payload is not None else None)
    except (httpx.HTTPError, ValueError) as exc:
        raise Unavailable("unreachable", str(exc)) from exc
    if response.status_code == 413:
        raise ServiceError("too_large", f"HTTP 413: sent {len(payload) if payload is not None else 0} bytes; never retried")
    try:
        data = response.json()
    except ValueError as exc:
        raise ServiceError("protocol", f"service returned HTTP {response.status_code} without a JSON answer") from exc
    if not isinstance(data, dict):
        raise ServiceError("protocol", "service answer is not a JSON object")
    if not 200 <= response.status_code < 300:
        error = data.get("error", "http_error")
        cls = (CursorMismatch if response.status_code == 409 and error == "cursor_mismatch"
               else Invalid if response.status_code == 400 and error == "invalid"
               else Unavailable if response.status_code == 502 else ServiceError)
        raise cls(error, data.get("message", f"HTTP {response.status_code}"), data.get("detail", {}))
    if path == "/intake/session" and response.status_code != 202:
        raise ServiceError("protocol", f"intake expected 202, got {response.status_code}")
    if path.startswith("/intake/asset?") and response.status_code not in (200, 201):
        raise ServiceError("protocol", f"asset expected 201 or 200, got {response.status_code}")
    return data


def cursor(session: str) -> Cursor:
    return Cursor.model_validate(_call("GET", f"/sessions/{quote(session, safe='')}/cursor"))


#: What the last check learned of the store's maintenance; read by `capture.check`.
last_maintenance: dict = {}


def cursors(sessions: list[str]) -> dict[str, int]:
    """Return the store's message count for each of many sessions, in one read-only call. The answer also
    says when the store's maintenance last finished a job, kept in `last_maintenance`."""
    answer = _call("POST", "/sessions/cursors", {"sessions": sessions})
    counts = answer.get("counts")
    if not isinstance(counts, dict):
        raise ServiceError("protocol", "the cursors answer has no counts")
    last_maintenance.clear()
    last_maintenance.update(answer.get("maintenance") or {})
    return {s: int(counts.get(s, 0)) for s in sessions}


def label(session: str, kind: str, parent: str = "") -> dict:
    """Send the label for a session the store holds when it changed without a new message
    (for example, a Codex turn completes with a marker the reader does not count as a message)."""
    return _call("POST", f"/sessions/{quote(session, safe='')}/label", {"kind": kind, "parent": parent})


def intake(delta: Delta) -> Accepted:
    return Accepted.model_validate(_call("POST", "/intake/session", delta.model_dump(by_alias=True)))


def search(question: str, scope: str, k: int) -> Searched:
    return Searched.model_validate(_call("POST", "/search", {"question": question, "scope": scope, "k": k}))


def express(session: str, budget: int, mode: str) -> Expressed:
    return Expressed.model_validate(_call("POST", "/express", {"session": session, "budget": budget, "mode": mode}))


def asset(data: bytes, kind: str, mime: str) -> Stored:
    return Stored.model_validate(_call("POST", f"/intake/asset?kind={quote(kind, safe='')}", raw=data, mime=mime))
