"""model_bindings.py — what fulfils each task type now, as the store's settings say (packaging stage 1).

The Datalake Service keeps `models.<task_type>` in its settings: `{protocol, url, model, key_env}`, or null when
the task type is not connected. The Memory Builder Service reads them at start (`GET /settings`) and follows
every change (`GET /settings/events`), so a change applies from the next call. The tools ask
`narrate.llm(task_type)`, which takes the model, address and key name from here and the prompt, mode,
temperature, view, token ceiling and rank overrides from the roles file.

A key's VALUE is never held here or printed: `key_env` is the name of an environment variable, read at each call.
"""
from __future__ import annotations

import ipaddress
import json
import re
import threading
import time
import urllib.error
import urllib.request

PREFIX = "models."

#: A model service's key is named MODEL_KEY_<…>: a setting can name only a key the person put in the secrets for a
#: model service, never another service's variable. Checked again here, at use: a refused name is never read.
KEY_NAME = re.compile(r"^MODEL_KEY_[A-Z0-9_]+$")
KEY_RULE = "not connected: a key name must start with MODEL_KEY_"
METADATA_HOSTS = {"metadata.google.internal", "metadata"}


def key_name_allowed(name: str) -> bool:
    return name == "" or bool(KEY_NAME.match(name))


def url_refusal(url: str) -> str:
    """Why an address may not be called as a model service ("" when it may): not http(s), a user or password in
    it, a link-local address (169.254.0.0/16, fe80::/10) or a cloud metadata host. Local host and private
    ranges (Tailscale's 100.64.0.0/10 included) stay allowed: our model services live there."""
    from urllib.parse import urlsplit
    try:
        u = urlsplit(url)
        host = (u.hostname or "").rstrip(".").lower()
    except ValueError:
        return "not connected: the url does not read"
    if u.scheme not in ("http", "https") or not host:
        return "not connected: the url must be http:// or https:// with a host"
    if u.username or u.password:
        return "not connected: the url carries a user or password"
    if host in METADATA_HOSTS or host.endswith(".metadata.google.internal"):
        return "not connected: the url names a cloud metadata host"
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return ""
    mapped = getattr(ip, "ipv4_mapped", None)
    if ip.is_link_local or (mapped is not None and mapped.is_link_local):
        return "not connected: the url is a link-local address"
    return ""


def refusal(value: dict) -> str:
    """Why a set binding is refused at use ("" when it is not): its key name or its address."""
    if not key_name_allowed(value.get("key_env") or ""):
        return KEY_RULE
    return url_refusal(value.get("url") or "")


class Bindings:
    """The `models.*` settings, by task type. Thread-safe; `rev` is the settings' revision last seen."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._values: dict[str, dict | None] = {}
        self.rev = -1
        self.loaded = False
        self.source = ""

    def replace(self, settings: dict, rev: int, source: str) -> None:
        values = {k[len(PREFIX):]: (v or {}).get("value") for k, v in (settings or {}).items() if k.startswith(PREFIX)}
        with self._lock:
            self._values = values
            self.rev, self.loaded, self.source = rev, True, source

    def update(self, key: str, value, rev: int) -> None:
        if not key.startswith(PREFIX):
            return
        with self._lock:
            self._values[key[len(PREFIX):]] = value
            self.rev = max(self.rev, rev)

    def get(self, task_type: str) -> dict | None:
        """The binding of a task type; None: not connected (unset), or a task type the settings do not list."""
        with self._lock:
            v = self._values.get(task_type)
            return dict(v) if isinstance(v, dict) else None

    def known(self, task_type: str) -> bool:
        with self._lock:
            return task_type in self._values

    def tasks(self) -> list[str]:
        with self._lock:
            return sorted(self._values)


def fetch(store: str, timeout: float = 30) -> tuple[dict, int] | None:
    """`GET /settings`: (settings, rev); None when the service has no settings calls (404: an older store)."""
    try:
        with urllib.request.urlopen(store.rstrip("/") + "/settings", timeout=timeout) as r:
            body = json.loads(r.read())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    return body.get("settings") or {}, int(body.get("rev") or 0)


def load(store: str) -> Bindings | None:
    """The bindings as the store holds them now, once; None when it has no settings calls."""
    got = fetch(store)
    if got is None:
        return None
    b = Bindings()
    b.replace(got[0], got[1], store)
    return b


def follow(store: str, bindings: Bindings, say=print, stop: threading.Event | None = None) -> None:
    """Follow `GET /settings/events` for ever (until `stop`): `all` replaces every binding, `setting` one,
    `lagged` reads `GET /settings` again; reconnected whenever the stream drops."""
    backoff = 1
    while not (stop and stop.is_set()):
        try:
            req = urllib.request.Request(store.rstrip("/") + "/settings/events", headers={"accept": "text/event-stream"})
            with urllib.request.urlopen(req, timeout=None) as r:
                backoff = 1
                event, data = "", []
                for raw in r:
                    if stop and stop.is_set():
                        return
                    line = raw.decode("utf-8", "replace").rstrip("\r\n")
                    if line.startswith("event:"):
                        event = line[6:].strip()
                    elif line.startswith("data:"):
                        data.append(line[5:].lstrip())
                    elif line == "":
                        if event or data:
                            _handle(store, bindings, event, "\n".join(data), say)
                        event, data = "", []
        except Exception as e:                          # noqa: BLE001
            say(f"settings: the change stream dropped ({type(e).__name__}); reconnecting")
        time.sleep(backoff)
        backoff = min(backoff * 2, 30)


def _handle(store: str, bindings: Bindings, event: str, data: str, say) -> None:
    if event == "all":
        body = json.loads(data)
        bindings.replace(body.get("settings") or {}, int(body.get("rev") or 0), store)
    elif event == "setting":
        body = json.loads(data)
        key = body.get("key") or ""
        bindings.update(key, body.get("value"), int(body.get("rev") or 0))
        if key.startswith(PREFIX):
            v = body.get("value")
            say(f"settings: {key} is now " + (f"{v.get('model')} at {v.get('url')} ({v.get('protocol')})"
                                              if isinstance(v, dict) else "unset (not connected)"))
    elif event == "lagged":
        got = fetch(store)
        if got is not None:
            bindings.replace(got[0], got[1], store)


# ---- at use: the host resolved and vetted, the call pinned to the vetted address, no redirect -------------------

import functools
import http.client
import socket
import urllib.request

#: How a host is resolved (a test puts its own here).
RESOLVE = socket.getaddrinfo


class Refused(Exception):
    """An address a model call may not go to; nothing was sent."""


def _ip_refused(ip) -> bool:
    mapped = getattr(ip, "ipv4_mapped", None)
    return ip.is_link_local or (mapped is not None and mapped.is_link_local)


def vet(url: str) -> tuple[str, str]:
    """Resolve the url's host and vet EVERY address it resolves to: none may be link-local (169.254.0.0/16,
    fe80::/10, IPv4-mapped forms), and the name may not be a metadata host. Answers (host, the vetted address the
    call connects to). Raises `Refused`."""
    from urllib.parse import urlsplit
    why = url_refusal(url)
    if why:
        raise Refused(why)
    u = urlsplit(url)
    host, port = u.hostname, u.port or (443 if u.scheme == "https" else 80)
    try:
        infos = RESOLVE(host, port, type=socket.SOCK_STREAM)
    except OSError as e:
        raise Refused(f"not connected: the url's host does not resolve ({type(e).__name__})") from None
    addrs = [i[4][0].split("%")[0] for i in infos]
    if not addrs:
        raise Refused("not connected: the url's host resolves to nothing")
    for a in addrs:
        if _ip_refused(ipaddress.ip_address(a)):
            raise Refused("not connected: the url's host resolves to a link-local address")
    return host, addrs[0]


class _PinnedHTTP(http.client.HTTPConnection):
    def __init__(self, *a, pinned: str, **k):
        super().__init__(*a, **k)
        self._pinned = pinned

    def connect(self):
        self.sock = socket.create_connection((self._pinned, self.port), self.timeout, self.source_address)


class _PinnedHTTPS(http.client.HTTPSConnection):
    def __init__(self, *a, pinned: str, **k):
        super().__init__(*a, **k)
        self._pinned = pinned

    def connect(self):
        sock = socket.create_connection((self._pinned, self.port), self.timeout, self.source_address)
        self.sock = self._context.wrap_socket(sock, server_hostname=self.host)   # the name kept for TLS


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, "a redirect is refused on a model call", headers, fp)


def opener(url: str):
    """An opener for one model call to `url`: connected to the address `vet` passed (the Host header and TLS name
    kept), refusing any redirect. Raises `Refused`."""
    _, pinned = vet(url)

    class H(urllib.request.HTTPHandler):
        def http_open(self, req):
            return self.do_open(functools.partial(_PinnedHTTP, pinned=pinned), req)

    class S(urllib.request.HTTPSHandler):
        def https_open(self, req):
            return self.do_open(functools.partial(_PinnedHTTPS, pinned=pinned, context=self._context), req)

    return urllib.request.build_opener(H, S, _NoRedirect)


def pin_session(session, url: str) -> None:
    """Pin a `requests` session (GLiNER2's API client's) to the address `vet` passes for `url` NOW: every request
    to that host connects to the vetted address (the Host header and the TLS name kept), a request to any other
    host is refused, and no redirect is followed. Raises `Refused`. Called again for every job, so a name that
    resolves elsewhere later is vetted again before anything is sent."""
    from urllib.parse import urlsplit, urlunsplit
    from requests.adapters import HTTPAdapter

    host, ip = vet(url)

    class Pinned(HTTPAdapter):
        def send(self, request, **kw):
            u = urlsplit(request.url)
            if (u.hostname or "").rstrip(".").lower() != host.rstrip(".").lower():
                raise Refused(f"not connected: a call to another host than the vetted one ({u.hostname})")
            netloc = (f"[{ip}]" if ":" in ip else ip) + (f":{u.port}" if u.port else "")
            request.url = urlunsplit(u._replace(netloc=netloc))
            request.headers["Host"] = u.netloc
            if u.scheme == "https":
                self.poolmanager.connection_pool_kw.update(server_hostname=host, assert_hostname=host)
            return super().send(request, **kw)

    adapter = Pinned()
    for prefix in ("http://", "https://"):
        session.mount(prefix, adapter)
    session.max_redirects = 0           # a redirect raises TooManyRedirects: refused, never followed
