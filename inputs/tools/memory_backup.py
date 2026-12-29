#!/usr/bin/env python3
"""memory_backup.py — Customer Memory backup, verification, and restore engine for Pioneer Memory.

Subcommands:
    init     Validate and claim a backup folder once by writing its `.pioneer-backup.json` marker.
    create   Read-only MVCC snapshot of all present LanceDB tables + allowlisted local state ->
             deduplicated assets-pool/ + dated YYYY-MM-DD/ (.tar.zst + MANIFEST.json + RECOVERY.md + SHA256SUMS).
             Requires an already-claimed folder unless `--init` is passed explicitly.
    verify   Verify SHA256SUMS, assets-pool integrity, manifest completeness, and archive readability.
    restore  Verify and restore a snapshot into a target SeaweedFS table bucket (+ optional state folder).
    list     List dated snapshots owned by this store and their sizes.
    prune    Enforce daily/weekly retention on verified snapshots owned by this store (never deleting pinned ones).

Security & safety invariants:
  - Strictly read-only against source stores (zero Lance tags created, zero write locks).
  - Streams Arrow RecordBatches in bounded memory (stays well under the Datalake cgroup ceiling).
  - Claimed-root folder invariant (.pioneer-backup.json with store_id), FD/(st_dev, st_ino) pinning,
    private staging (.pioneer-backup-tmp/<uuid>/), and safe lstat-only pruning.
  - Allowlist-only state archive (settings-key, ws-key, and secrets files are never archived).
  - Pure Python 3.14 stdlib compression.zstd + hardened member-by-member tar extraction (no external zstd
    binary required on Python 3.14+; zero private paths or credential files read directly).
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import datetime as dt
import errno
import fcntl
import getpass
import hashlib
import io
import json
import os
import pathlib
import re
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterator

try:
    from compression import zstd as _stdlib_zstd  # Python 3.14+ stdlib
except ImportError:
    _stdlib_zstd = None  # type: ignore[assignment]

TABLES: tuple[str, ...] = (
    "raw",
    "session_cache",
    "narrative_summary",
    "digest_run",
    "session_summary",
    "narrative_run",
    "nodes",
    "edges",
    "node_embedding",
    "hot_buffer",
    "flush_log",
    "edge_removals",
    "jobs",
    "session_stats",
    "assets",
    "parse_error",
)
HOME_TABLES: tuple[str, ...] = (
    "digest_run",
    "edges",
    "narrative_run",
    "narrative_summary",
    "node_embedding",
    "nodes",
    "session_cache",
    "session_summary",
)
NON_ASSET_TABLES: tuple[str, ...] = tuple(t for t in TABLES if t != "assets")

NAMESPACE = "lance"
MARKER_FILENAME = ".pioneer-backup.json"
STAGING_DIRNAME = ".pioneer-backup-tmp"
LOCK_FILENAME = "backup.lock"
SAVE_LOCK_FILENAME = "save.lock"

MIN_FREE_FLOOR_BYTES = 5 * 1024 * 1024 * 1024  # 5 GiB minimum free on destination
ASSET_SHARD_TARGET_BYTES = 1_000_000_000
ASSET_SHARD_MAX_ROWS = 2_500

# Explicit allowlist of non-secret paths inside STATE_DIR that may enter state.tar.zst.
# `store-id` carries the stable per-store identity across load-beside-then-switch restores so
# existing backup folders keep matching after bucket names change.
# `assets/pending` (exact sub-path only — never `assets/*.part` upload scratch) preserves freshly
# posted attachments that have not yet landed in the `assets` Lance table.
STATE_ALLOWLIST: tuple[str, ...] = (
    "store-id",
    "settings.json",
    "nightly.json",
    "reembed.json",
    "narrate-idle.json",
    "spool",
    "assets/pending",
    "pass.jsonl",
    "maintain.jsonl",
)

PENDING_ASSET_FILE_RE = re.compile(r"^[0-9a-f]{64}\.(?:json|bin)$")

FORBIDDEN_FILENAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".env.prod",
        ".env.test",
        ".env.dev",
        "seaweedfs-s3.json",
        "secrets",
        "settings-key",
        "ws-key",
    }
)
FORBIDDEN_PREFIXES: tuple[str, ...] = (
    ".env",
    "settings-key",
    "ws-key",
)
FORBIDDEN_SUFFIXES: tuple[str, ...] = (".pem", ".key", ".p12", ".pfx")

STATE_TAR_EXCLUDES: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*secret*",
    "settings-key",
    "settings-key*",
    "ws-key",
    "ws-key*",
    "*.key",
    "*.pem",
    "seaweedfs-s3.json",
    "*.sock",
    "*.lock",
    "pid",
)

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("S3_SECRET_KEY assignment", re.compile(r"S3_(?:DATALAKE_|MEMORY_BUILDER_)?SECRET_KEY\s*=\s*(?!<)\S+")),
    ("AWS_SECRET_ACCESS_KEY assignment", re.compile(r"AWS_SECRET_ACCESS_KEY\s*=\s*(?!<)\S+")),
    ("MODEL_KEY assignment", re.compile(r"MODEL_KEY_[A-Z0-9_]+\s*=\s*(?!<)\S+")),
    ("OpenAI-style secret key", re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_\-]{20,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z\-_]{30,}\b")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b")),
    ("Private key block", re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----")),
)

BLOCKED_OS_ROOTS: tuple[str, ...] = (
    "/etc",
    "/proc",
    "/sys",
    "/dev",
    "/boot",
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/var",
    "/opt",
    "/tmp",
    "/srv",
    "/root",
    "/System",
    "/Library",
)

SNAPSHOT_ID_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:-(\d{6}))?$")

# Fixed plain-English messages for every error code (never expose raw tracebacks or host paths to UI).
ERROR_MESSAGES: dict[str, str] = {
    "already_running": "A backup is already running.",
    "no_destination": "Choose a backup folder before starting a backup.",
    "invalid_destination": "That folder cannot be used for Memory backups. Choose a regular folder inside your home directory or on an external drive.",
    "symlink_not_allowed": "Backup destinations cannot use symbolic links. Choose the real folder path instead.",
    "unsafe_permissions": "That backup path passes through a shared folder that other users can modify. Choose a private folder instead.",
    "destination_unreachable": "The backup folder or drive is not reachable right now. Check that the drive is connected.",
    "destination_not_empty": "That folder already has other files in it. Choose an empty folder, a new subfolder, or an existing Pioneer backup folder.",
    "destination_other_store": "That folder already holds backups from a different Pioneer Memory store. Choose a separate folder for this store.",
    "insufficient_space": "Not enough free space on the backup drive to complete this backup safely.",
    "same_filesystem_space": "Not enough free space would remain on the drive shared with your live Memory after this backup. Choose an external drive or free up space.",
    "secret_detected": "Backup stopped because a credential-like file or token was detected in staged metadata.",
    "store_unreachable": "Could not read your Memory store to start the backup.",
    "verification_failed": "The backup finished writing but failed integrity verification, so it was discarded.",
    "backup_failed": "The backup could not be completed.",
}

_JSON_MODE = False


class BackupError(Exception):
    def __init__(
        self,
        code: str,
        message: str | None = None,
        exit_code: int = 1,
        detail: str | None = None,
    ) -> None:
        self.code = code if code in ERROR_MESSAGES else "backup_failed"
        self.message = message or ERROR_MESSAGES.get(self.code, ERROR_MESSAGES["backup_failed"])
        self.exit_code = exit_code
        self.detail = detail
        super().__init__(self.message)


def sanitize_error_detail(raw: str) -> str:
    """Return a short, secret-free diagnostic detail suitable for CLI display and logs."""
    text = " ".join(str(raw or "").split())
    if not text:
        return ""
    for _name, pat in SECRET_PATTERNS:
        text = pat.sub("<redacted>", text)
    home = os.environ.get("HOME")
    if home and len(home) > 1:
        text = text.replace(home, "~")
    if len(text) > 240:
        text = text[:237] + "..."
    return text


def _store_id_slug(store_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", store_id or "store").strip("_")
    return (cleaned or "store")[:32]


def emit(event: str, **fields: Any) -> None:
    if _JSON_MODE:
        payload = {"event": event, **fields}
        print(json.dumps(payload, separators=(",", ":"), sort_keys=True), flush=True)
    else:
        ts = dt.datetime.now().strftime("%H:%M:%S")
        if event == "stage":
            pct = fields.get("percent")
            prefix = f"{pct:>3}% " if pct is not None else ""
            print(f"[memory-backup {ts}] {prefix}{fields.get('detail', fields.get('stage', ''))}", flush=True)
        elif event == "warning":
            print(f"[memory-backup {ts}] WARNING ({fields.get('code', '')}): {fields.get('message', '')}", flush=True)
        elif event == "done":
            print(
                f"[memory-backup {ts}] DONE snapshot={fields.get('snapshot_id')} "
                f"bytes={fields.get('size_bytes')} tables={fields.get('tables')} seconds={fields.get('seconds')}",
                flush=True,
            )
        elif event == "error":
            print(f"ERROR ({fields.get('code')}): {fields.get('message')}", file=sys.stderr, flush=True)
        else:
            print(f"[memory-backup {ts}] {event}: {fields}", flush=True)


@dataclass(frozen=True)
class PathContext:
    home: str
    user: str
    state_dir: str | None = None
    spike_dir: str | None = None
    live_data_dir: str | None = None
    backup_tmpdir: str | None = None
    euid: int = field(default_factory=os.geteuid)
    egid: int = field(default_factory=os.getegid)

    @classmethod
    def from_env(
        cls,
        *,
        state_dir: str | None = None,
        spike_dir: str | None = None,
        live_data_dir: str | None = None,
    ) -> "PathContext":
        home = os.environ.get("HOME") or str(pathlib.Path.home())
        try:
            user = os.environ.get("USER") or getpass.getuser()
        except Exception:
            user = ""
        return cls(
            home=home,
            user=user,
            state_dir=state_dir or None,
            spike_dir=spike_dir or None,
            live_data_dir=live_data_dir or None,
            backup_tmpdir=os.environ.get("MEMORY_BACKUP_TMPDIR") or None,
        )


def _norm_lexical(raw: str) -> str:
    """Collapse repeated slashes and strip trailing slash (except root '/')."""
    if raw == "/":
        return "/"
    parts = [p for p in raw.split("/") if p]
    return "/" + "/".join(parts) if parts else "/"


def _is_equal_or_child(path_str: str, root_str: str) -> bool:
    p = _norm_lexical(path_str)
    r = _norm_lexical(root_str)
    if r == "/":
        return True
    return p == r or p.startswith(r + "/")


def _canonical_if_exists(path_str: str) -> str:
    p = _norm_lexical(path_str)
    if os.path.exists(p):
        try:
            return os.path.realpath(p)
        except OSError:
            return p
    return p


def _check_dir_permissions(st: os.stat_result, is_target: bool, parent_dev: int | None, ctx: PathContext) -> None:
    """Reject world-writable non-sticky directories and foreign group-writable ancestors."""
    if not stat.S_ISDIR(st.st_mode):
        return
    # Allow a removable mountpoint owned by the user (e.g. FAT32/exFAT mounted under /run/media/<user>/...)
    # when checking the target itself; still strictly check every ancestor above it.
    if is_target and parent_dev is not None and st.st_dev != parent_dev and st.st_uid == ctx.euid:
        return
    mode = stat.S_IMODE(st.st_mode)
    is_sticky = bool(mode & stat.S_ISVTX)
    if (mode & stat.S_IWOTH) and not is_sticky:
        raise BackupError("unsafe_permissions")
    if (mode & stat.S_IWGRP) and not is_sticky and st.st_uid != 0 and st.st_uid != ctx.euid and st.st_gid != ctx.egid:
        raise BackupError("unsafe_permissions")


def _has_disallowed_path_char(raw: str) -> bool:
    for ch in raw:
        cp = ord(ch)
        if cp < 32 or cp == 0x7F:
            return True
        # Reject Unicode bidirectional override/isolate control characters.
        if cp in (0x061C, 0x200E, 0x200F) or (0x202A <= cp <= 0x202E) or (0x2066 <= cp <= 0x2069):
            return True
    return False


def validate_destination_path(raw: str, ctx: PathContext) -> pathlib.Path:
    """Rule-based backup destination validator.

    Must agree 100% with Rust `service::backup::validate_destination` on
    `inputs/tools/fixtures/backup_path_cases.json`.
    """
    if not raw or not isinstance(raw, str):
        raise BackupError("invalid_destination")
    if _has_disallowed_path_char(raw):
        raise BackupError("invalid_destination")
    if not raw.startswith("/"):
        raise BackupError("invalid_destination")

    raw_segments = [seg for seg in raw.split("/") if seg != ""]
    if not raw_segments:
        raise BackupError("invalid_destination")
    for seg in raw_segments:
        if seg in (".", ".."):
            raise BackupError("invalid_destination")

    # Walk from root down to deepest existing ancestor verifying zero symlinks and safe permissions.
    cur = "/"
    deepest_existing = "/"
    remaining_start = len(raw_segments)
    parent_dev: int | None = None
    try:
        parent_dev = os.lstat("/").st_dev
    except OSError:
        parent_dev = None

    for idx, seg in enumerate(raw_segments):
        nxt = f"/{seg}" if cur == "/" else f"{cur}/{seg}"
        try:
            st = os.lstat(nxt)
        except FileNotFoundError:
            remaining_start = idx
            break
        except PermissionError as e:
            raise BackupError("destination_unreachable") from e
        except OSError as e:
            if e.errno in (errno.ENOENT, errno.ENOTDIR):
                remaining_start = idx
                break
            raise BackupError("destination_unreachable") from e

        if stat.S_ISLNK(st.st_mode):
            raise BackupError("symlink_not_allowed")
        is_target = idx == len(raw_segments) - 1
        if is_target and not stat.S_ISDIR(st.st_mode):
            raise BackupError("invalid_destination", "The backup destination path points to a file instead of a folder.")
        if not is_target and not stat.S_ISDIR(st.st_mode):
            raise BackupError("invalid_destination")
        _check_dir_permissions(st, is_target=is_target, parent_dev=parent_dev, ctx=ctx)
        parent_dev = st.st_dev
        deepest_existing = nxt
        cur = nxt

    # Canonicalize deepest existing ancestor and rejoin remaining literal leaf segments.
    try:
        canon_ancestor = os.path.realpath(deepest_existing)
    except OSError:
        canon_ancestor = deepest_existing
    tail = raw_segments[remaining_start:]
    normalized = _norm_lexical(os.path.join(canon_ancestor, *tail) if tail else canon_ancestor)

    if normalized == "/":
        raise BackupError("invalid_destination")

    # Reject $HOME itself and ANY hidden folder directly under $HOME (~/.*).
    if ctx.home:
        home_norm = _canonical_if_exists(ctx.home)
        if normalized == home_norm:
            raise BackupError("invalid_destination")
        if home_norm != "/" and normalized.startswith(home_norm + "/"):
            rel_home = normalized[len(home_norm) + 1 :]
            first_seg = rel_home.split("/", 1)[0]
            if first_seg.startswith("."):
                raise BackupError("invalid_destination")

    # Reject blocked OS roots, allowing /var/home/<current_user>/... on immutable Linux desktops.
    for os_root in BLOCKED_OS_ROOTS:
        if _is_equal_or_child(normalized, os_root):
            if os_root == "/var" and ctx.user:
                var_home_prefix = f"/var/home/{ctx.user}/"
                if normalized.startswith(var_home_prefix):
                    rest = normalized[len(var_home_prefix) :]
                    if rest and not rest.startswith("."):
                        continue
            raise BackupError("invalid_destination")

    # Reject /run EXCEPT /run/media/<current_user>/<drive>[/...] (desktop removable drive mounts).
    if _is_equal_or_child(normalized, "/run"):
        allowed_run = False
        if ctx.user:
            user_media_root = f"/run/media/{ctx.user}"
            if normalized.startswith(user_media_root + "/"):
                rest = normalized[len(user_media_root) + 1 :]
                if rest and not rest.startswith("."):
                    allowed_run = True
        if not allowed_run:
            raise BackupError("invalid_destination")

    # Reject self-nesting or ancestor overlap with live store, state, app, or backup staging tmpdir.
    for protected in (ctx.state_dir, ctx.spike_dir, ctx.live_data_dir, ctx.backup_tmpdir):
        if not protected:
            continue
        prot_norm = _canonical_if_exists(protected)
        if _is_equal_or_child(normalized, prot_norm) or _is_equal_or_child(prot_norm, normalized):
            raise BackupError("invalid_destination")

    return pathlib.Path(normalized)


def resolve_store_id(explicit: str, state_dir: str | None, fallback_bucket: str) -> str:
    """Resolve stable store_id: explicit arg, else persistent STATE_DIR/store-id, else bucket name."""
    if explicit and explicit.strip():
        return explicit.strip()
    if state_dir:
        sd = pathlib.Path(state_dir)
        sid_path = sd / "store-id"
        if sid_path.is_file() and not sid_path.is_symlink():
            val = sid_path.read_text(encoding="utf-8").strip()
            if val:
                return val
        if sd.is_dir():
            val = uuid.uuid4().hex
            tmp = sd / f".store-id.tmp.{os.getpid()}"
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(val + "\n")
            os.replace(tmp, sid_path)
            return val
    return fallback_bucket


def _work_root() -> str | None:
    if os.environ.get("MEMORY_BACKUP_TMPDIR"):
        p = pathlib.Path(os.environ["MEMORY_BACKUP_TMPDIR"])
        p.mkdir(parents=True, exist_ok=True)
        return str(p)
    return "/var/tmp" if pathlib.Path("/var/tmp").is_dir() else None


def s3_opts() -> dict[str, str]:
    ak = os.environ.get("S3_DATALAKE_ACCESS_KEY") or os.environ.get("S3_ACCESS_KEY") or ""
    sk = os.environ.get("S3_DATALAKE_SECRET_KEY") or os.environ.get("S3_SECRET_KEY") or ""
    if not ak or not sk:
        raise BackupError("store_unreachable", "Memory store credentials are not available in this environment.")
    return {
        "endpoint": os.environ.get("S3_ENDPOINT", "http://127.0.0.1:8333"),
        "region": os.environ.get("S3_REGION", "us-east-1"),
        "allow_http": os.environ.get("S3_ALLOW_HTTP", "true"),
        "aws_access_key_id": ak,
        "aws_secret_access_key": sk,
    }


def catalog_call(method: str, path: str) -> tuple[int, Any]:
    opts = s3_opts()
    base = os.environ.get("S3_CATALOG", "http://127.0.0.1:9101").rstrip("/")
    req = urllib.request.Request(
        base + path,
        method=method,
        data=b"{}" if method == "POST" else None,
        headers={
            "x-api-key": f"{opts['aws_access_key_id']}:{opts['aws_secret_access_key']}",
            "content-type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            body = r.read()
            return r.status, (json.loads(body) if body else {})
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def schema_fingerprint(schema: Any) -> str:
    canonical = [[f.name, str(f.type), bool(f.nullable)] for f in schema]
    raw = json.dumps(canonical, separators=(",", ":"), sort_keys=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def schema_columns(schema: Any) -> list[dict[str, Any]]:
    return [{"name": f.name, "type": str(f.type), "nullable": bool(f.nullable)} for f in schema]


def is_forbidden_filename(name: str) -> bool:
    base = pathlib.Path(name).name.lower()
    if not base:
        return False
    if base in FORBIDDEN_FILENAMES:
        return True
    if any(base.startswith(p) for p in FORBIDDEN_PREFIXES):
        return True
    if any(base.endswith(s) for s in FORBIDDEN_SUFFIXES):
        return True
    return False


def scan_text_for_secrets(text: str, label: str) -> list[str]:
    hits: list[str] = []
    for name, pat in SECRET_PATTERNS:
        if pat.search(text):
            hits.append(f"{label}: matched pattern '{name}'")
    return hits


@contextlib.contextmanager
def _open_tar_zst_write(out_archive: pathlib.Path, level: int = 3) -> Iterator[tarfile.TarFile]:
    """Open a .tar.zst for streaming writes using Python 3.14 stdlib compression.zstd (no external binary)."""
    if _stdlib_zstd is not None:
        with _stdlib_zstd.open(out_archive, mode="wb", level=level) as zf:
            with tarfile.open(fileobj=zf, mode="w|") as tf:
                yield tf
        return
    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        raise BackupError("backup_failed", "Zstd compression is unavailable in this Python runtime.")
    proc = subprocess.Popen(
        [zstd_bin, f"-{level}", "-q", "-f", "-o", str(out_archive)],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    try:
        with tarfile.open(fileobj=proc.stdin, mode="w|") as tf:
            yield tf
        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise BackupError("backup_failed", f"Archive compression failed: {stderr_out.strip()}")
    except BaseException:
        try:
            proc.stdin.close()
        except Exception:
            pass
        proc.kill()
        proc.wait()
        raise


@contextlib.contextmanager
def _open_tar_zst_read(archive: pathlib.Path) -> Iterator[tarfile.TarFile]:
    """Open a .tar.zst for streaming reads using Python 3.14 stdlib compression.zstd."""
    if _stdlib_zstd is not None:
        with _stdlib_zstd.open(archive, mode="rb") as zf:
            with tarfile.open(fileobj=zf, mode="r|") as tf:
                yield tf
        return
    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        raise BackupError("verification_failed", "Zstd decompression is unavailable in this Python runtime.")
    proc = subprocess.Popen(
        [zstd_bin, "-d", "-q", "-c", str(archive)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
            yield tf
        proc.stdout.close()
        stderr_out = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        rc = proc.wait()
        if rc != 0:
            raise BackupError("verification_failed", f"Archive decompression failed: {stderr_out.strip()}")
    except BaseException:
        try:
            proc.stdout.close()
        except Exception:
            pass
        proc.kill()
        proc.wait()
        raise


def _add_path_to_tar(tf: tarfile.TarFile, src: pathlib.Path, arcname: str) -> None:
    """Recursively add regular files and directories to a tarfile, skipping symlinks."""
    st = os.lstat(src)
    if stat.S_ISLNK(st.st_mode):
        return
    if stat.S_ISDIR(st.st_mode):
        info = tarfile.TarInfo(name=arcname)
        info.type = tarfile.DIRTYPE
        info.mode = 0o700
        info.mtime = int(st.st_mtime)
        tf.addfile(info)
        for child in sorted(src.iterdir(), key=lambda p: p.name):
            _add_path_to_tar(tf, child, f"{arcname}/{child.name}")
    elif stat.S_ISREG(st.st_mode):
        info = tarfile.TarInfo(name=arcname)
        info.type = tarfile.REGTYPE
        info.mode = 0o600
        info.size = st.st_size
        info.mtime = int(st.st_mtime)
        with src.open("rb") as f:
            tf.addfile(info, f)


def tar_zst_create_dir(src_dir: pathlib.Path, arc_root: str, out_archive: pathlib.Path, level: int = 3) -> None:
    with _open_tar_zst_write(out_archive, level=level) as tf:
        _add_path_to_tar(tf, src_dir, arc_root)
    _try_chmod(out_archive, 0o600)


def pack_state_allowlist(state_dir: pathlib.Path, out_archive: pathlib.Path, level: int = 3) -> list[str]:
    """Pack ONLY explicitly allowlisted non-secret files from STATE_DIR into state.tar.zst."""
    packed: list[str] = []
    emitted_dirs: set[str] = {"state"}

    def ensure_arc_parents(tf: tarfile.TarFile, rel_posix: str) -> None:
        parts = rel_posix.split("/")
        cur = "state"
        for p in parts[:-1]:
            cur = f"{cur}/{p}"
            if cur not in emitted_dirs:
                di = tarfile.TarInfo(name=cur)
                di.type = tarfile.DIRTYPE
                di.mode = 0o700
                tf.addfile(di)
                emitted_dirs.add(cur)

    with _open_tar_zst_write(out_archive, level=level) as tf:
        root_info = tarfile.TarInfo(name="state")
        root_info.type = tarfile.DIRTYPE
        root_info.mode = 0o700
        tf.addfile(root_info)

        for entry_name in STATE_ALLOWLIST:
            src = state_dir / entry_name
            try:
                # Refuse symlinks on every component of nested allowlist paths (e.g. assets/pending).
                walk = state_dir
                for part in pathlib.PurePosixPath(entry_name).parts:
                    walk = walk / part
                    wst = os.lstat(walk)
                    if stat.S_ISLNK(wst.st_mode):
                        raise FileNotFoundError
                st = os.lstat(src)
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(st.st_mode):
                continue
            if is_forbidden_filename(entry_name):
                continue
            if stat.S_ISREG(st.st_mode):
                ensure_arc_parents(tf, entry_name)
                # Read into bytes first so a concurrently appended log file cannot cause TarInfo size mismatch.
                data = src.read_bytes()
                info = tarfile.TarInfo(name=f"state/{entry_name}")
                info.type = tarfile.REGTYPE
                info.mode = 0o600
                info.size = len(data)
                info.mtime = int(st.st_mtime)
                tf.addfile(info, io.BytesIO(data))
                packed.append(entry_name)
            elif stat.S_ISDIR(st.st_mode):
                ensure_arc_parents(tf, entry_name)
                dir_arc = f"state/{entry_name}"
                if dir_arc not in emitted_dirs:
                    dinfo = tarfile.TarInfo(name=dir_arc)
                    dinfo.type = tarfile.DIRTYPE
                    dinfo.mode = 0o700
                    dinfo.mtime = int(st.st_mtime)
                    tf.addfile(dinfo)
                    emitted_dirs.add(dir_arc)
                is_pending_assets = entry_name == "assets/pending"
                for root, dirs, files in os.walk(src, followlinks=False):
                    root_p = pathlib.Path(root)
                    if is_pending_assets:
                        dirs[:] = []
                    else:
                        dirs[:] = sorted(
                            d
                            for d in dirs
                            if not stat.S_ISLNK(os.lstat(root_p / d).st_mode) and not is_forbidden_filename(d)
                        )
                    for d in dirs:
                        rel = (root_p / d).relative_to(state_dir).as_posix()
                        d_arc = f"state/{rel}"
                        if d_arc not in emitted_dirs:
                            di = tarfile.TarInfo(name=d_arc)
                            di.type = tarfile.DIRTYPE
                            di.mode = 0o700
                            tf.addfile(di)
                            emitted_dirs.add(d_arc)
                    for fname in sorted(files):
                        if is_pending_assets and PENDING_ASSET_FILE_RE.fullmatch(fname) is None:
                            continue
                        fp = root_p / fname
                        try:
                            fst = os.lstat(fp)
                        except FileNotFoundError:
                            continue
                        if stat.S_ISLNK(fst.st_mode) or not stat.S_ISREG(fst.st_mode):
                            continue
                        if is_forbidden_filename(fname) or "secret" in fname.lower():
                            continue
                        try:
                            data = fp.read_bytes()
                        except FileNotFoundError:
                            continue
                        rel = fp.relative_to(state_dir).as_posix()
                        fi = tarfile.TarInfo(name=f"state/{rel}")
                        fi.type = tarfile.REGTYPE
                        fi.mode = 0o600
                        fi.size = len(data)
                        fi.mtime = int(fst.st_mtime)
                        tf.addfile(fi, io.BytesIO(data))
                        packed.append(rel)
    _try_chmod(out_archive, 0o600)
    return packed


def scan_archive_names_for_secrets(tar_path: pathlib.Path) -> list[str]:
    hits: list[str] = []
    with _open_tar_zst_read(tar_path) as tf:
        for member in tf:
            name = member.name
            base = pathlib.Path(name).name.lower()
            if is_forbidden_filename(name) or "secret" in base:
                hits.append(f"{tar_path.name}: forbidden filename '{name}'")
    return hits


def tar_zst_test(archive: pathlib.Path) -> int:
    count = 0
    try:
        with _open_tar_zst_read(archive) as tf:
            for member in tf:
                count += 1
                if member.isfile():
                    f = tf.extractfile(member)
                    if f is not None:
                        while f.read(1024 * 1024):
                            pass
    except BackupError:
        raise
    except Exception as e:
        raise BackupError("verification_failed", f"Archive unreadable ({archive.name}): {e}") from e
    return count


def _validate_tar_member_relpath(raw_name: str) -> pathlib.PurePosixPath:
    if not raw_name or "\x00" in raw_name:
        raise BackupError("verification_failed", "Archive contains an invalid member name.")
    if raw_name.startswith("/") or raw_name.startswith("\\"):
        raise BackupError("verification_failed", f"Archive member uses an absolute path: {raw_name!r}")
    parts = [p for p in raw_name.replace("\\", "/").split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise BackupError("verification_failed", f"Archive member escapes target folder: {raw_name!r}")
    if ":" in parts[0]:
        raise BackupError("verification_failed", f"Archive member contains a drive prefix: {raw_name!r}")
    return pathlib.PurePosixPath(*parts)


def tar_zst_safe_extract(archive: pathlib.Path, dest_dir: pathlib.Path) -> list[str]:
    """Hardened member-by-member extraction.

    Refuses symlinks, hardlinks, devices, FIFOs, absolute paths, and `..` traversal; never restores
    owners or archive mode bits (forces 0700 dirs and 0600 files).
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    _try_chmod(dest_dir, 0o700)
    root_real = dest_dir.resolve()
    extracted: list[str] = []

    with _open_tar_zst_read(archive) as tf:
        for member in tf:
            if member.issym() or member.islnk() or member.isdev() or member.ischr() or member.isblk() or member.isfifo():
                raise BackupError("verification_failed", f"Archive contains disallowed special entry: {member.name!r}")
            if not (member.isdir() or member.isfile()):
                raise BackupError("verification_failed", f"Archive contains unsupported entry type: {member.name!r}")

            rel = _validate_tar_member_relpath(member.name)
            target = root_real.joinpath(*rel.parts)
            try:
                target.relative_to(root_real)
            except ValueError as e:
                raise BackupError("verification_failed", f"Archive member escapes target directory: {member.name!r}") from e

            # Verify no parent component inside dest_dir is a symlink.
            walk = root_real
            for part in rel.parts[:-1]:
                walk = walk / part
                if walk.exists():
                    st = os.lstat(walk)
                    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                        raise BackupError("verification_failed", "Archive extraction encountered an unexpected symlink.")
                else:
                    os.mkdir(walk, 0o700)

            if member.isdir():
                if target.exists():
                    st = os.lstat(target)
                    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                        raise BackupError("verification_failed", "Archive extraction encountered an unexpected symlink.")
                else:
                    os.mkdir(target, 0o700)
            else:
                if target.exists():
                    st = os.lstat(target)
                    if stat.S_ISLNK(st.st_mode):
                        raise BackupError("verification_failed", "Archive extraction refused to overwrite a symlink.")
                src_f = tf.extractfile(member)
                if src_f is None:
                    raise BackupError("verification_failed", f"Archive file unreadable: {member.name!r}")
                fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "wb") as out_f:
                    shutil.copyfileobj(src_f, out_f, length=1024 * 1024)
                _try_chmod(target, 0o600)
                extracted.append(rel.as_posix())

    return extracted


def _try_chmod(path: pathlib.Path, mode: int) -> bool:
    """Attempt chmod; returns True if chmod succeeded, False on EPERM/ENOTSUP/EACCES/EROFS."""
    try:
        os.chmod(path, mode)
        return True
    except OSError as e:
        if e.errno in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EACCES, errno.EROFS):
            return False
        raise


def probe_permissions_enforced(pioneer_dir: pathlib.Path, pioneer_file: pathlib.Path) -> bool:
    """Decide permissions_enforced by stat'ing a Pioneer-created dir and file.

    Never chmods a pre-existing user mountpoint; inspects both chmod outcome AND resulting mode bits.
    """
    dir_ok = _try_chmod(pioneer_dir, 0o700)
    file_ok = _try_chmod(pioneer_file, 0o600)
    if not (dir_ok and file_ok):
        return False
    try:
        st_d = os.lstat(pioneer_dir)
        st_f = os.lstat(pioneer_file)
    except OSError:
        return False
    return (stat.S_IMODE(st_d.st_mode) & 0o077) == 0 and (stat.S_IMODE(st_f.st_mode) & 0o077) == 0


@contextlib.contextmanager
def acquire_backup_lock(lock_path: pathlib.Path) -> Iterator[None]:
    """Acquire shared non-blocking exclusive flock across HTTP, timer, and CLI callers."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        # Brief retry tolerates a microsecond LOCK_SH readiness probe from the Datalake Service
        # while still failing fast when another real backup holds LOCK_EX.
        acquired = False
        for attempt in range(5):
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except BlockingIOError:
                if attempt == 4:
                    raise BackupError("already_running", exit_code=2)
                time.sleep(0.02)
        if not acquired:
            raise BackupError("already_running", exit_code=2)
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def wait_for_active_saves(save_lock_path: pathlib.Path, timeout_s: float = 120.0) -> None:
    """Wait until any in-flight Datalake save (`flush`/`save_all`) releases its shared lock.

    Must be called AFTER acquiring `backup.lock` and BEFORE packing `state.tar.zst` or pinning
    tables so rows already taken off the spool land in LanceDB (or return to the spool on error)
    before the snapshot begins. Fails closed on timeout rather than taking a torn snapshot.
    """
    save_lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(save_lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    deadline = time.monotonic() + max(0.0, timeout_s)
    acquired = False
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                return
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise BackupError(
                        "already_running",
                        "A Memory save is still running; try the backup again in a moment.",
                        exit_code=2,
                    )
                time.sleep(0.1)
    finally:
        try:
            if acquired:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


class PinnedDestination:
    """Record destination (st_dev, st_ino) via O_DIRECTORY|O_NOFOLLOW and re-check before risky steps."""

    def __init__(self, path: pathlib.Path) -> None:
        self.path = path
        self.fd: int = -1
        self.dev: int = 0
        self.ino: int = 0

    def open_and_pin(self) -> None:
        try:
            self.fd = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        except OSError as e:
            if e.errno == errno.ELOOP:
                raise BackupError("symlink_not_allowed") from e
            raise BackupError("destination_unreachable") from e
        st = os.fstat(self.fd)
        self.dev = st.st_dev
        self.ino = st.st_ino

    def verify(self) -> None:
        try:
            st = os.lstat(self.path)
        except OSError as e:
            raise BackupError("destination_unreachable") from e
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise BackupError("symlink_not_allowed")
        if (st.st_dev, st.st_ino) != (self.dev, self.ino):
            raise BackupError("symlink_not_allowed", "The backup destination folder changed while the backup was running.")

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def __enter__(self) -> "PinnedDestination":
        self.open_and_pin()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def ensure_claimed_destination(
    dest: pathlib.Path,
    store_id: str,
    *,
    require_marker: bool = False,
) -> tuple[bool, pathlib.Path]:
    """Ensure destination obeys the claimed-root invariant (.pioneer-backup.json with matching store_id).

    When `require_marker=True` (used by service-started backups), the folder AND its matching marker
    must already exist so an unplugged persistent mountpoint (empty folder on root disk) is refused
    with `destination_unreachable` instead of silently landing backups on the system drive.
    Returns (created_dest_dir, marker_path).
    """
    created_dest = False
    if not dest.exists():
        if require_marker:
            raise BackupError("destination_unreachable")
        parent = dest.parent
        try:
            pst = os.lstat(parent)
        except OSError as e:
            raise BackupError("destination_unreachable") from e
        if stat.S_ISLNK(pst.st_mode) or not stat.S_ISDIR(pst.st_mode):
            raise BackupError("destination_unreachable")
        try:
            os.mkdir(dest, 0o700)
            created_dest = True
        except OSError as e:
            raise BackupError("destination_unreachable") from e
    else:
        st = os.lstat(dest)
        if stat.S_ISLNK(st.st_mode):
            raise BackupError("symlink_not_allowed")
        if not stat.S_ISDIR(st.st_mode):
            raise BackupError("invalid_destination")

    marker_path = dest / MARKER_FILENAME
    try:
        mst = os.lstat(marker_path)
        if stat.S_ISLNK(mst.st_mode) or not stat.S_ISREG(mst.st_mode):
            raise BackupError("symlink_not_allowed")
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        if marker.get("store_id") != store_id:
            raise BackupError("destination_other_store")
    except FileNotFoundError:
        if require_marker:
            raise BackupError(
                "destination_unreachable",
                "The backup drive is not connected (the folder is missing its Pioneer backup marker).",
            )
        entries = list(dest.iterdir())
        if entries:
            raise BackupError("destination_not_empty")
        marker_data = {
            "format_version": 1,
            "store_id": store_id,
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        }
        tmp_marker = dest / f".{MARKER_FILENAME}.tmp.{os.getpid()}"
        fd = os.open(tmp_marker, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(marker_data, indent=2, sort_keys=True) + "\n")
        os.replace(tmp_marker, marker_path)
    except json.JSONDecodeError as e:
        raise BackupError("destination_other_store") from e

    return created_dest, marker_path


def recover_stale_artifacts(
    dest: pathlib.Path,
    store_id: str,
    pinned_dest: PinnedDestination,
    work_root: pathlib.Path | None = None,
) -> dict[str, list[str]]:
    """Clean up leftover staging/work dirs after an earlier killed run (safe once backup.lock is held).

    If an interrupted publish left a `replaced-*` snapshot in `.pioneer-backup-tmp/` whose snapshot ID
    is missing from `dest`, restore it back into `dest` instead of deleting it.
    """
    restored: list[str] = []
    removed_stage: list[str] = []
    removed_work: list[str] = []

    pinned_dest.verify()
    staging_root = dest / STAGING_DIRNAME
    if staging_root.exists():
        st = os.lstat(staging_root)
        if not stat.S_ISLNK(st.st_mode) and stat.S_ISDIR(st.st_mode):
            for child in sorted(staging_root.iterdir(), key=lambda p: p.name):
                pinned_dest.verify()
                try:
                    cst = os.lstat(child)
                except OSError:
                    continue
                if stat.S_ISLNK(cst.st_mode):
                    continue
                if child.name.startswith("replaced-") and stat.S_ISDIR(cst.st_mode):
                    mf = child / "MANIFEST.json"
                    sf = child / "SHA256SUMS"
                    try:
                        if (
                            mf.is_file()
                            and not mf.is_symlink()
                            and sf.is_file()
                            and not sf.is_symlink()
                        ):
                            m = json.loads(mf.read_text(encoding="utf-8"))
                            sid = str(m.get("snapshot_id") or "")
                            if m.get("store_id") == store_id and SNAPSHOT_ID_RE.fullmatch(sid):
                                target = dest / sid
                                if not target.exists():
                                    os.replace(child, target)
                                    restored.append(sid)
                                    continue
                    except Exception:
                        pass
                if stat.S_ISDIR(cst.st_mode):
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
                removed_stage.append(child.name)

    wr = work_root or (pathlib.Path(_work_root()) if _work_root() else None)
    if wr is not None and wr.is_dir() and not wr.is_symlink():
        my_uid = os.geteuid()
        work_prefix = f"pioneer-backup-{_store_id_slug(store_id)}-"
        for child in wr.iterdir():
            if not child.name.startswith(work_prefix):
                continue
            try:
                cst = os.lstat(child)
            except OSError:
                continue
            if stat.S_ISLNK(cst.st_mode) or not stat.S_ISDIR(cst.st_mode) or cst.st_uid != my_uid:
                continue
            shutil.rmtree(child, ignore_errors=True)
            removed_work.append(child.name)

    return {"restored": restored, "removed_stage": removed_stage, "removed_work": removed_work}


def dir_size_bytes(root: pathlib.Path, exclude_top: set[str] | None = None) -> int:
    total = 0
    if not root.exists():
        return 0
    exclude_top = exclude_top or set()
    for p in root.iterdir():
        if p.name in exclude_top:
            continue
        try:
            st = os.lstat(p)
        except OSError:
            continue
        if stat.S_ISLNK(st.st_mode):
            continue
        if stat.S_ISREG(st.st_mode):
            total += st.st_size
        elif stat.S_ISDIR(st.st_mode):
            for dp, _dns, fns in os.walk(p, followlinks=False):
                dp_p = pathlib.Path(dp)
                for fn in fns:
                    try:
                        fst = os.lstat(dp_p / fn)
                        if not stat.S_ISLNK(fst.st_mode) and stat.S_ISREG(fst.st_mode):
                            total += fst.st_size
                    except OSError:
                        continue
    return total


def is_owned_snapshot_dir(p: pathlib.Path, store_id: str | None) -> tuple[bool, dict[str, Any] | None]:
    """Return (is_owned_snapshot, manifest_dict) using lstat (skips symlinks, requires MANIFEST.json + SHA256SUMS)."""
    try:
        st = os.lstat(p)
    except OSError:
        return False, None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return False, None
    if SNAPSHOT_ID_RE.fullmatch(p.name) is None:
        return False, None
    mf = p / "MANIFEST.json"
    sf = p / "SHA256SUMS"
    try:
        mst = os.lstat(mf)
        sst = os.lstat(sf)
    except OSError:
        return False, None
    if stat.S_ISLNK(mst.st_mode) or not stat.S_ISREG(mst.st_mode):
        return False, None
    if stat.S_ISLNK(sst.st_mode) or not stat.S_ISREG(sst.st_mode):
        return False, None
    try:
        manifest = json.loads(mf.read_text(encoding="utf-8"))
    except Exception:
        return False, None
    if store_id is not None and manifest.get("store_id") != store_id:
        return False, None
    return True, manifest


def latest_snapshot_size_bytes(dest: pathlib.Path, store_id: str) -> int:
    candidates: list[pathlib.Path] = []
    if not dest.is_dir():
        return 0
    for p in dest.iterdir():
        ok, _ = is_owned_snapshot_dir(p, store_id)
        if ok:
            candidates.append(p)
    if not candidates:
        return 0
    newest = sorted(candidates, key=lambda x: x.name)[-1]
    return dir_size_bytes(newest)


def check_free_space(
    dest: pathlib.Path,
    store_id: str,
    *,
    state_dir: pathlib.Path | None = None,
    live_data_dir: pathlib.Path | None = None,
    same_fs_min_free_gib: float | None = None,
) -> tuple[int, int]:
    """Enforce scaled free space + scaled same-filesystem guard. Returns (free_bytes, required_bytes)."""
    usage = shutil.disk_usage(dest)
    free_bytes = int(usage.free)
    last_bytes = latest_snapshot_size_bytes(dest, store_id)
    required_bytes = max(MIN_FREE_FLOOR_BYTES, int(last_bytes * 1.5 + 1024 * 1024 * 1024))
    if free_bytes < required_bytes:
        raise BackupError(
            "insufficient_space",
            f"Not enough free space on the backup drive ({free_bytes / 1024**3:.1f} GiB free; "
            f"at least {required_bytes / 1024**3:.1f} GiB required).",
        )

    dest_dev = os.lstat(dest).st_dev
    same_fs = False
    for ref in (live_data_dir, state_dir):
        if ref is not None and ref.exists():
            try:
                if os.lstat(ref).st_dev == dest_dev:
                    same_fs = True
                    break
            except OSError:
                pass

    if same_fs:
        estimated_needed = max(last_bytes, 1024 * 1024 * 1024)
        if same_fs_min_free_gib is not None:
            same_fs_floor = max(0, int(same_fs_min_free_gib * (1024**3)))
        else:
            # Scale with store size: leave at least max(5 GiB, 2x estimated snapshot) free after backup.
            same_fs_floor = max(MIN_FREE_FLOOR_BYTES, int(estimated_needed * 2.0))
        if same_fs_floor > 0 and free_bytes - estimated_needed < same_fs_floor:
            raise BackupError(
                "same_filesystem_space",
                f"Backing up to the same drive as your live Memory requires at least "
                f"{same_fs_floor / 1024**3:.1f} GiB to remain free after the backup "
                f"({free_bytes / 1024**3:.1f} GiB currently free). Choose an external drive or free up space.",
            )

    return free_bytes, required_bytes


def write_sha256sums(directory: pathlib.Path) -> pathlib.Path:
    entries: list[str] = []
    for root, dirs, files in os.walk(directory, followlinks=False):
        root_p = pathlib.Path(root)
        dirs[:] = sorted(d for d in dirs if not stat.S_ISLNK(os.lstat(root_p / d).st_mode))
        for fn in sorted(files):
            if fn == "SHA256SUMS" and root_p == directory:
                continue
            fp = root_p / fn
            st = os.lstat(fp)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                continue
            rel = fp.relative_to(directory).as_posix()
            entries.append(f"{sha256_file(fp)}  {rel}")
    out = directory / "SHA256SUMS"
    tmp = directory / f".SHA256SUMS.tmp.{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write("\n".join(entries) + "\n")
    os.replace(tmp, out)
    return out


def verify_sha256sums(directory: pathlib.Path, only_files: set[str] | None = None) -> int:
    sums_path = directory / "SHA256SUMS"
    try:
        sst = os.lstat(sums_path)
    except OSError as e:
        raise BackupError("verification_failed", f"Missing SHA256SUMS in {directory.name}") from e
    if stat.S_ISLNK(sst.st_mode) or not stat.S_ISREG(sst.st_mode):
        raise BackupError("verification_failed", "SHA256SUMS is not a regular file.")

    checked = 0
    seen: set[str] = set()
    root_real = directory.resolve()
    for ln in sums_path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split("  ", 1)
        if len(parts) != 2:
            raise BackupError("verification_failed", "Malformed SHA256SUMS entry.")
        expected, rel = parts
        rel_clean = _validate_tar_member_relpath(rel)
        rel_str = rel_clean.as_posix()
        seen.add(rel_str)
        if only_files is not None and rel_str not in only_files:
            continue
        fp = root_real.joinpath(*rel_clean.parts)
        try:
            fst = os.lstat(fp)
        except OSError as e:
            raise BackupError("verification_failed", f"Missing snapshot file: {rel_str}") from e
        if stat.S_ISLNK(fst.st_mode) or not stat.S_ISREG(fst.st_mode):
            raise BackupError("verification_failed", f"Snapshot entry is not a regular file: {rel_str}")
        actual = sha256_file(fp)
        if actual != expected:
            raise BackupError("verification_failed", f"Checksum mismatch on {rel_str}")
        checked += 1
    if only_files is not None:
        missing = sorted(only_files - seen)
        if missing:
            raise BackupError("verification_failed", f"Required files missing from SHA256SUMS: {missing}")
    return checked


def render_recovery_md(manifest: dict[str, Any]) -> str:
    snap_id = manifest["snapshot_id"]
    tables = manifest["tables"]
    hb = manifest.get("hot_buffer_summary", {})
    perms_enforced = manifest.get("permissions_enforced", True)
    rows_lines = "\n".join(
        f"| `{t}` | {tables[t].get('version', 'absent')} | {tables[t].get('rows', 0):,} | "
        f"`{(tables[t].get('schema_sha256') or 'absent')[:12]}` |"
        for t in TABLES
        if t in tables
    )
    perm_notice = ""
    if not perms_enforced:
        perm_notice = (
            "\n> **Drive Permission Warning:** This drive does not enforce private permissions; "
            "anyone with access to the drive can read this unencrypted backup.\n"
        )
    return f"""# Pioneer Memory — Backup & Restore Guide

**Snapshot:** `{snap_id}`  
**Created At:** `{manifest['created_at']}`  
**Total Live Rows:** `{manifest['total_rows']:,}` across `{len(tables)}` tables  
**Hot Buffer Summary:** `{hb.get('total', 0)}` rows (`ready={hb.get('ready', 0)}`, `unready={hb.get('unready', 0)}`)  
**Pinned:** `{manifest.get('pinned') or 'no'}`
{perm_notice}
---

## What This Backup Contains

- **Full, unencrypted copy of your Memory:** All 16 Memory tables (`tables/*.lance.tar.zst`), your deduplicated attachment pool (`../assets-pool/`), and non-secret local state (`state.tar.zst`).
- **No Pioneer credential files:** API keys, service launch secrets (`settings-key`, `ws-key`), and `~/.pioneer/secrets` are intentionally excluded. Keep this backup drive as private as you keep your own Memory.
- **Integrity manifest:** `MANIFEST.json` records expected row counts and Arrow schemas for every table, and `SHA256SUMS` covers every file in this snapshot and in `../assets-pool/`.

---

## How to Verify This Backup

```bash
pioneer backup verify <path-to-this-snapshot>
```

---

## How to Restore Safely

Always restore through the guided CLI command (never overwrite a running store directly):

```bash
pioneer restore <path-to-this-snapshot>
```

`pioneer restore` checks every SHA-256 checksum first, loads the snapshot beside your current Memory into a fresh bucket, verifies exact 16-table row and schema parity, re-anchors `flush_log`, keeps your current model endpoints and backup settings untouched until you confirm, and switches cleanly only after verification passes.

---

## Expected 16-Table Parity Reference

| Table | Source Version | Expected Rows | Schema SHA-256 (prefix) |
| :--- | ---: | ---: | :--- |
{rows_lines}
"""


def _read_hot_buffer_summary(ds: Any) -> dict[str, int]:
    total = ds.count_rows()
    if total == 0:
        return {"total": 0, "ready": 0, "unready": 0}
    cols = set(ds.schema.names)
    if "ready" not in cols:
        return {"total": total, "ready": total, "unready": 0}
    ready_vals = ds.to_table(columns=["ready"]).column("ready").to_pylist()
    ready = sum(1 for v in ready_vals if v)
    return {"total": total, "ready": ready, "unready": total - ready}


def _read_raw_max_seq(ds: Any) -> int | None:
    if ds.count_rows() == 0 or "seq" not in set(ds.schema.names):
        return None
    import pyarrow.compute as pc

    max_v: int | None = None
    for batch in ds.to_batches(columns=["seq"], batch_size=65536):
        m = pc.max(batch.column(0)).as_py()
        if m is not None and (max_v is None or m > max_v):
            max_v = int(m)
    return max_v


def _read_flush_log_versions(fl_ds: Any) -> dict[str, int]:
    """Read the newest flush_log row (highest flush_id lexicographically) and return {table: version}."""
    if fl_ds.count_rows() == 0:
        return {}
    cols = set(fl_ds.schema.names)
    if "flush_id" not in cols or "version" not in cols:
        return {}
    tbl = fl_ds.to_table(columns=["flush_id", "version"])
    fids = tbl.column("flush_id").to_pylist()
    vers = tbl.column("version").to_pylist()
    best_fid = ""
    best_ver_raw = ""
    for fid, ver in zip(fids, vers):
        fs = str(fid or "")
        if fs >= best_fid and ver:
            best_fid = fs
            best_ver_raw = str(ver)
    if not best_ver_raw:
        return {}
    try:
        parsed = json.loads(best_ver_raw)
        if isinstance(parsed, dict):
            return {str(k): int(v) for k, v in parsed.items() if isinstance(v, (int, float)) and int(v) >= 1}
    except Exception:
        pass
    return {}


def _is_table_not_found_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "not found" in msg
        or "does not exist" in msg
        or "no such file" in msg
        or "404" in msg
        or "nosuchkey" in msg
    )


def _stream_lance_copy(
    src_ds: Any,
    out_uri: str,
    out_storage_options: dict[str, str] | None = None,
    batch_size: int = 2048,
) -> int:
    import lance
    import pyarrow as pa

    schema = src_ds.schema
    n = src_ds.count_rows()
    if n == 0:
        empty = pa.Table.from_pylist([], schema=schema)
        lance.write_dataset(empty, out_uri, mode="create", storage_options=out_storage_options)
        return 0

    def gen():
        for b in src_ds.to_batches(batch_size=batch_size, batch_readahead=1, fragment_readahead=1):
            yield b

    reader = pa.RecordBatchReader.from_batches(schema, gen())
    lance.write_dataset(
        reader,
        out_uri,
        mode="create",
        storage_options=out_storage_options,
        max_rows_per_group=batch_size,
    )
    return n


def _boto3_s3():
    import boto3
    from botocore.config import Config

    opts = s3_opts()
    return boto3.client(
        "s3",
        endpoint_url=opts["endpoint"],
        aws_access_key_id=opts["aws_access_key_id"],
        aws_secret_access_key=opts["aws_secret_access_key"],
        region_name=opts["region"],
        config=Config(s3={"addressing_style": "path"}),
    )


def _sync_pending_s3_assets(
    state_dir: pathlib.Path | None,
    source_bucket: str,
    assets_bucket: str | None,
    pool_dir: pathlib.Path,
    already_seen: set[str],
    s3_client: Any = None,
) -> list[dict[str, Any]]:
    """Sync S3-native pending attachments (`STATE_DIR/assets/pending/<sha256>.json`) into assets-pool/s3-objects/."""
    if state_dir is None:
        return []
    pending_dir = state_dir / "assets" / "pending"
    try:
        pst = os.lstat(pending_dir)
    except OSError:
        return []
    if stat.S_ISLNK(pst.st_mode) or not stat.S_ISDIR(pst.st_mode):
        return []

    resolved_assets_bucket = assets_bucket or os.environ.get("S3_ASSETS_BUCKET") or f"{source_bucket}-assets"
    s3_dir = pool_dir / "s3-objects"
    extra: list[dict[str, Any]] = []
    s3 = s3_client

    for entry in sorted(pending_dir.iterdir(), key=lambda p: p.name):
        if not entry.name.endswith(".json") or PENDING_ASSET_FILE_RE.fullmatch(entry.name) is None:
            continue
        try:
            est = os.lstat(entry)
        except OSError:
            continue
        if stat.S_ISLNK(est.st_mode) or not stat.S_ISREG(est.st_mode):
            continue
        sha_l = entry.name[:-5].lower()
        if sha_l in already_seen:
            continue
        # If inline `.bin` exists beside `.json`, it travels inside `state.tar.zst` already.
        if (pending_dir / f"{sha_l}.bin").exists():
            continue
        try:
            meta = json.loads(entry.read_text(encoding="utf-8"))
        except Exception:
            continue
        skey = meta.get("s3_key")
        if not skey:
            continue
        s3_dir.mkdir(parents=True, exist_ok=True)
        _try_chmod(s3_dir, 0o700)
        dst = s3_dir / sha_l
        if not (dst.is_file() and not dst.is_symlink() and sha256_file(dst) == sha_l):
            if s3 is None:
                s3 = _boto3_s3()
            resp = s3.get_object(Bucket=resolved_assets_bucket, Key=str(skey))
            body = resp["Body"]
            tmp_dst = s3_dir / f".{sha_l}.tmp.{os.getpid()}"
            h = hashlib.sha256()
            try:
                fd = os.open(tmp_dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "wb") as f:
                    while True:
                        chunk = body.read(1024 * 1024)
                        if not chunk:
                            break
                        h.update(chunk)
                        f.write(chunk)
            finally:
                body.close()
            if h.hexdigest() != sha_l:
                tmp_dst.unlink(missing_ok=True)
                raise BackupError("verification_failed", "A pending attachment checksum did not match while backing up.")
            os.replace(tmp_dst, dst)
            _try_chmod(dst, 0o600)
        already_seen.add(sha_l)
        extra.append(
            {
                "sha256": sha_l,
                "kind": str(meta.get("kind") or "file"),
                "mime": str(meta.get("mime") or "application/octet-stream"),
                "byte_len": int(meta.get("byte_len") or dst.stat().st_size),
                "s3_key": str(skey),
                "pool_rel": f"s3-objects/{sha_l}",
            }
        )
    return extra


def _sync_s3_native_assets_pool(
    assets_ds: Any,
    source_bucket: str,
    assets_bucket: str | None,
    pool_dir: pathlib.Path,
    stage_dir: pathlib.Path,
    local_work: pathlib.Path,
    state_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    resolved_assets_bucket = assets_bucket or os.environ.get("S3_ASSETS_BUCKET") or f"{source_bucket}-assets"
    schema = assets_ds.schema
    total_rows = assets_ds.count_rows()
    schema_sha = schema_fingerprint(schema)

    local_tbl = local_work / "assets.lance"
    if local_tbl.exists():
        shutil.rmtree(local_tbl)
    _stream_lance_copy(assets_ds, str(local_tbl), out_storage_options=None, batch_size=2048)
    out_arc = stage_dir / "tables" / "assets.lance.tar.zst"
    tar_zst_create_dir(local_tbl, "assets.lance", out_arc, level=3)
    shutil.rmtree(local_tbl)

    s3_dir = pool_dir / "s3-objects"
    s3_dir.mkdir(parents=True, exist_ok=True)
    _try_chmod(s3_dir, 0o700)
    idx_path = pool_dir / "index.json"
    if idx_path.is_file() and not idx_path.is_symlink():
        index = json.loads(idx_path.read_text(encoding="utf-8"))
    else:
        index = {"version": 1, "keys": {}, "shards": {}}

    s3_objects: list[dict[str, Any]] = []
    seen: set[str] = set()
    s3 = None
    if total_rows > 0:
        meta_tbl = assets_ds.to_table(columns=["sha256", "kind", "mime", "byte_len", "s3_key"])
        s3 = _boto3_s3()
        for sha, kind, mime, blen, skey in zip(
            meta_tbl.column("sha256").to_pylist(),
            meta_tbl.column("kind").to_pylist(),
            meta_tbl.column("mime").to_pylist(),
            meta_tbl.column("byte_len").to_pylist(),
            meta_tbl.column("s3_key").to_pylist(),
        ):
            sha_l = str(sha).strip().lower()
            if not re.fullmatch(r"[0-9a-f]{64}", sha_l) or sha_l in seen:
                continue
            seen.add(sha_l)
            key = str(skey or f"assets/{sha_l}")
            dst = s3_dir / sha_l
            if not (dst.is_file() and not dst.is_symlink() and sha256_file(dst) == sha_l):
                resp = s3.get_object(Bucket=resolved_assets_bucket, Key=key)
                body = resp["Body"]
                tmp_dst = s3_dir / f".{sha_l}.tmp.{os.getpid()}"
                h = hashlib.sha256()
                try:
                    fd = os.open(tmp_dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
                    with os.fdopen(fd, "wb") as f:
                        while True:
                            chunk = body.read(1024 * 1024)
                            if not chunk:
                                break
                            h.update(chunk)
                            f.write(chunk)
                finally:
                    body.close()
                if h.hexdigest() != sha_l:
                    tmp_dst.unlink(missing_ok=True)
                    raise BackupError("verification_failed", "An attachment checksum did not match while backing up.")
                os.replace(tmp_dst, dst)
                _try_chmod(dst, 0o600)
            s3_objects.append(
                {
                    "sha256": sha_l,
                    "kind": str(kind or "file"),
                    "mime": str(mime or "application/octet-stream"),
                    "byte_len": int(blen or dst.stat().st_size),
                    "s3_key": key,
                    "pool_rel": f"s3-objects/{sha_l}",
                }
            )

    s3_objects.extend(
        _sync_pending_s3_assets(state_dir, source_bucket, assets_bucket, pool_dir, seen, s3_client=s3)
    )

    tmp_idx = pool_dir / f".index.json.tmp.{os.getpid()}"
    fd = os.open(tmp_idx, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(index, indent=2, sort_keys=True) + "\n")
    os.replace(tmp_idx, idx_path)
    write_sha256sums(pool_dir)

    return {
        "storage": "s3_native",
        "source_version": assets_ds.version,
        "total_rows": total_rows,
        "unique_keys": len(s3_objects),
        "schema_sha256": schema_sha,
        "columns": schema_columns(schema),
        "assets_archive": "tables/assets.lance.tar.zst",
        "shards": [],
        "key_counts": {},
        "s3_objects": sorted(s3_objects, key=lambda r: r["sha256"]),
    }


def _sync_inline_assets_pool(
    assets_ds: Any,
    pool_dir: pathlib.Path,
    stage_parent: pathlib.Path,
    local_work: pathlib.Path,
    stamp: str,
) -> dict[str, Any]:
    import lance
    import pyarrow as pa

    pool_dir.mkdir(parents=True, exist_ok=True)
    _try_chmod(pool_dir, 0o700)
    idx_path = pool_dir / "index.json"
    if idx_path.is_file() and not idx_path.is_symlink():
        index = json.loads(idx_path.read_text(encoding="utf-8"))
    else:
        index = {"version": 1, "keys": {}, "shards": {}}

    schema = assets_ds.schema
    total_rows = assets_ds.count_rows()
    schema_sha = schema_fingerprint(schema)

    if total_rows == 0:
        tmp_idx = pool_dir / f".index.json.tmp.{os.getpid()}"
        fd = os.open(tmp_idx, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(index, indent=2, sort_keys=True) + "\n")
        os.replace(tmp_idx, idx_path)
        write_sha256sums(pool_dir)
        return {
            "source_version": assets_ds.version,
            "total_rows": 0,
            "unique_keys": 0,
            "schema_sha256": schema_sha,
            "columns": schema_columns(schema),
            "shards": [],
            "key_counts": {},
        }

    meta_tbl = assets_ds.to_table(columns=["sha256", "kind", "mime"])
    key_counts: collections.Counter[str] = collections.Counter()
    for s, k, m in zip(
        meta_tbl.column("sha256").to_pylist(),
        meta_tbl.column("kind").to_pylist(),
        meta_tbl.column("mime").to_pylist(),
    ):
        key_counts[f"{s}|{k}|{m}"] += 1

    existing_keys: dict[str, str] = index["keys"]
    missing_keys = {k for k in key_counts if k not in existing_keys}

    if missing_keys:
        shard_idx = 0
        captured: set[str] = set()
        buf_batches: list[Any] = []
        buf_keys: list[str] = []
        buf_bytes = 0
        buf_rows = 0

        def flush_shard() -> None:
            nonlocal shard_idx, buf_batches, buf_keys, buf_bytes, buf_rows
            if not buf_batches:
                return
            shard_base = f"assets-batch-{stamp}-{shard_idx:03d}"
            shard_file = f"{shard_base}.lance.tar.zst"
            shard_dir = local_work / f"{shard_base}.lance"
            if shard_dir.exists():
                shutil.rmtree(shard_dir)
            tbl = pa.Table.from_batches(buf_batches, schema=schema)
            lance.write_dataset(tbl, str(shard_dir), mode="create")
            staged_archive = stage_parent / shard_file
            tar_zst_create_dir(shard_dir, f"{shard_base}.lance", staged_archive, level=1)
            shutil.rmtree(shard_dir)
            digest = sha256_file(staged_archive)
            sz = staged_archive.stat().st_size
            os.replace(staged_archive, pool_dir / shard_file)
            for k in buf_keys:
                existing_keys[k] = shard_file
            index["shards"][shard_file] = {"sha256": digest, "bytes": sz, "rows": buf_rows}
            shard_idx += 1
            buf_batches = []
            buf_keys = []
            buf_bytes = 0
            buf_rows = 0

        for batch in assets_ds.to_batches(batch_size=32):
            b_shas = batch.column("sha256").to_pylist()
            b_kinds = batch.column("kind").to_pylist()
            b_mimes = batch.column("mime").to_pylist()
            b_lens = batch.column("byte_len").to_pylist() if "byte_len" in set(schema.names) else [0] * len(b_shas)
            keep_idx: list[int] = []
            keep_keys: list[str] = []
            keep_bytes = 0
            for i, (s, k, m, bl) in enumerate(zip(b_shas, b_kinds, b_mimes, b_lens)):
                ck = f"{s}|{k}|{m}"
                if ck in missing_keys and ck not in captured:
                    captured.add(ck)
                    keep_idx.append(i)
                    keep_keys.append(ck)
                    keep_bytes += int(bl or 0)
            if keep_idx:
                buf_batches.append(batch.take(pa.array(keep_idx, type=pa.int32())))
                buf_keys.extend(keep_keys)
                buf_bytes += keep_bytes
                buf_rows += len(keep_idx)
                if buf_bytes >= ASSET_SHARD_TARGET_BYTES or buf_rows >= ASSET_SHARD_MAX_ROWS:
                    flush_shard()
        flush_shard()
        if missing_keys - captured:
            raise BackupError("backup_failed", "Not all attachment records could be captured.")

    tmp_idx = pool_dir / f".index.json.tmp.{os.getpid()}"
    fd = os.open(tmp_idx, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(index, indent=2, sort_keys=True) + "\n")
    os.replace(tmp_idx, idx_path)
    write_sha256sums(pool_dir)

    needed_shards = sorted({existing_keys[k] for k in key_counts})
    return {
        "source_version": assets_ds.version,
        "total_rows": total_rows,
        "unique_keys": len(key_counts),
        "schema_sha256": schema_sha,
        "columns": schema_columns(schema),
        "shards": needed_shards,
        "key_counts": dict(sorted(key_counts.items())),
    }


def choose_snapshot_id(dest: pathlib.Path, store_id: str, now: dt.datetime) -> tuple[str, bool]:
    """Choose a unique server-generated snapshot ID (YYYY-MM-DD, or YYYY-MM-DD-HHMMSS if today already exists).

    Never overwrites or replaces an earlier same-day snapshot (whether pinned or unpinned).
    Returns (snapshot_id, replace_existing_unpinned=False).
    """
    _ = store_id
    day = now.strftime("%Y-%m-%d")
    candidate = dest / day
    if not candidate.exists():
        return day, False
    ts_id = now.strftime("%Y-%m-%d-%H%M%S")
    if (dest / ts_id).exists():
        ts_id = f"{ts_id}-{secrets.token_hex(2)}"
    return ts_id, False


def _previous_present_tables(dest: pathlib.Path, store_id: str) -> set[str]:
    """Return the set of tables recorded as present in this store's newest existing snapshot."""
    if not dest.is_dir():
        return set()
    owned_snaps: list[tuple[str, dict[str, Any]]] = []
    for p in dest.iterdir():
        ok, m = is_owned_snapshot_dir(p, store_id)
        if ok and m is not None:
            owned_snaps.append((p.name, m))
    if not owned_snaps:
        return set()
    owned_snaps.sort(key=lambda x: x[0])
    latest_manifest = owned_snaps[-1][1]
    tables_map = latest_manifest.get("tables", {})
    return {t for t, info in tables_map.items() if isinstance(info, dict) and info.get("present", True)}


def _pin_source_tables(
    source_bucket: str,
    opts: dict[str, str],
    catalog_tables: set[str],
    previous_present: set[str],
    open_dataset: Any = None,
    allow_missing_previous: bool = False,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[str]]:
    """Pin all present tables in strict consistency order and fail closed on missing/regression tables.

    Order:
      1. `hot_buffer` and `edge_removals` FIRST (so any concurrent flush leaves items in both buffer
         and home tables rather than dropping them from both).
      2. `flush_log` SECOND (read newest `flush_id` version map).
      3. `HOME_TABLES` pinned at `flush_log`'s atomic version map.
      4. Remaining tables (`raw`, `jobs`, `session_stats`, `assets`, `parse_error`).
    """
    if open_dataset is None:
        import lance

        open_dataset = lance.dataset

    if "raw" not in catalog_tables:
        raise BackupError(
            "store_unreachable",
            "The required raw messages table is missing from the store catalog.",
        )
    if not allow_missing_previous:
        regressed = sorted((previous_present & set(TABLES)) - catalog_tables)
        if regressed:
            raise BackupError(
                "store_unreachable",
                f"Table(s) present in your previous backup are missing from the catalog ({', '.join(regressed)}); refusing to write an incomplete snapshot.",
            )

    pinned: dict[str, Any] = {}
    manifest_tables: dict[str, dict[str, Any]] = {}
    absent_tables: list[str] = []

    def record_present(t: str, ds_p: Any) -> None:
        pinned[t] = ds_p
        manifest_tables[t] = {
            "present": True,
            "version": ds_p.version,
            "rows": ds_p.count_rows(),
            "schema_sha256": schema_fingerprint(ds_p.schema),
            "columns": schema_columns(ds_p.schema),
        }

    def open_exact_latest(t: str) -> Any:
        uri = f"s3://{source_bucket}/{NAMESPACE}/{t}"
        try:
            ds_latest = open_dataset(uri, storage_options=opts)
            return open_dataset(uri, version=ds_latest.version, storage_options=opts)
        except Exception as e:
            raise BackupError(
                "store_unreachable",
                f"Could not read catalog-listed table {t}.",
                detail=sanitize_error_detail(f"{t}: {type(e).__name__}: {e}"),
            ) from e

    # Step 1: Pin hot_buffer and edge_removals BEFORE flush_log so concurrent flushes cannot drop items.
    for pre_t in ("hot_buffer", "edge_removals"):
        if pre_t in catalog_tables:
            record_present(pre_t, open_exact_latest(pre_t))
        else:
            absent_tables.append(pre_t)
            manifest_tables[pre_t] = {"present": False, "rows": 0}

    # Step 2: Pin flush_log and read newest home-table version map.
    pinned_home_versions: dict[str, int] = {}
    if "flush_log" in catalog_tables:
        fl_pinned = open_exact_latest("flush_log")
        record_present("flush_log", fl_pinned)
        pinned_home_versions = _read_flush_log_versions(fl_pinned)
    else:
        absent_tables.append("flush_log")
        manifest_tables["flush_log"] = {"present": False, "rows": 0}

    # Step 3 & 4: Pin HOME_TABLES at flush_log's atomic version set, and pin remaining tables.
    for t in TABLES:
        if t in manifest_tables:
            continue
        if t not in catalog_tables:
            absent_tables.append(t)
            manifest_tables[t] = {"present": False, "rows": 0}
            continue
        uri = f"s3://{source_bucket}/{NAMESPACE}/{t}"
        if t in HOME_TABLES and t in pinned_home_versions:
            target_v = pinned_home_versions[t]
            try:
                ds_pinned = open_dataset(uri, version=target_v, storage_options=opts)
            except Exception:
                ds_pinned = open_exact_latest(t)
                emit(
                    "warning",
                    code="flush_pin_fallback",
                    message=f"Table {t} used latest version {ds_pinned.version} because flush_log version {target_v} was no longer retained.",
                )
            record_present(t, ds_pinned)
        else:
            record_present(t, open_exact_latest(t))

    return pinned, manifest_tables, sorted(absent_tables)


def _safe_snapshot_subpath(snap_dir: pathlib.Path, rel_raw: str) -> pathlib.Path:
    """Resolve an archive path recorded in MANIFEST.json strictly inside snap_dir."""
    rel = _validate_tar_member_relpath(rel_raw)
    root_real = snap_dir.resolve()
    target = root_real.joinpath(*rel.parts)
    try:
        target.relative_to(root_real)
    except ValueError as e:
        raise BackupError("verification_failed", f"Manifest path escapes snapshot folder: {rel_raw!r}") from e
    return target


def _verify_snapshot(snap_dir: pathlib.Path, pool_dir: pathlib.Path, deep: bool = False) -> dict[str, Any]:
    if not snap_dir.is_dir() or snap_dir.is_symlink():
        raise BackupError("verification_failed", "Snapshot folder is missing or is a symlink.")
    n_snap = verify_sha256sums(snap_dir)
    manifest = json.loads((snap_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    assets_manifest = json.loads((snap_dir / "assets_manifest.json").read_text(encoding="utf-8"))

    missing_tables = [t for t in TABLES if t not in manifest.get("tables", {})]
    if missing_tables:
        raise BackupError("verification_failed", f"Snapshot manifest is missing tables: {missing_tables}")

    assets_present = manifest["tables"]["assets"].get("present", True) and assets_manifest.get("present", True)
    ref_shards = set(assets_manifest.get("shards", []))
    ref_s3_objs = {o["pool_rel"] for o in assets_manifest.get("s3_objects", [])}
    if assets_present or ref_s3_objs:
        verify_sha256sums(pool_dir, only_files=ref_shards | ref_s3_objs | {"index.json"})
    if assets_present:
        if assets_manifest.get("storage") == "s3_native" and assets_manifest.get("assets_archive"):
            tar_zst_test(_safe_snapshot_subpath(snap_dir, assets_manifest["assets_archive"]))
        if assets_manifest["total_rows"] != manifest["tables"]["assets"]["rows"]:
            raise BackupError("verification_failed", "Attachment manifest row count disagrees with snapshot manifest.")

    present_non_asset = [t for t in NON_ASSET_TABLES if manifest["tables"][t].get("present", True)]
    for t in present_non_asset:
        tar_zst_test(_safe_snapshot_subpath(snap_dir, manifest["tables"][t]["archive"]))
    if manifest.get("state"):
        tar_zst_test(_safe_snapshot_subpath(snap_dir, manifest["state"]["archive"]))

    if deep:
        import lance

        with tempfile.TemporaryDirectory(prefix="memory-verify-", dir=_work_root()) as td:
            td_p = pathlib.Path(td)
            for t in present_non_asset:
                tar_zst_safe_extract(_safe_snapshot_subpath(snap_dir, manifest["tables"][t]["archive"]), td_p)
                ds = lance.dataset(str(td_p / f"{t}.lance"))
                if ds.count_rows() != manifest["tables"][t]["rows"]:
                    raise BackupError("verification_failed", f"Row count mismatch while verifying {t}.")
                if schema_fingerprint(ds.schema) != manifest["tables"][t]["schema_sha256"]:
                    raise BackupError("verification_failed", f"Schema mismatch while verifying {t}.")
                shutil.rmtree(td_p / f"{t}.lance")

    present_count = len(present_non_asset) + (1 if assets_present else 0)
    emit(
        "stage",
        stage="verified",
        percent=95,
        detail=f"Verified {n_snap} files and {present_count} present table(s) ({manifest['total_rows']:,} rows).",
    )
    return manifest


def _parse_snapshot_date(name: str) -> dt.date | None:
    m = SNAPSHOT_ID_RE.fullmatch(name)
    if not m:
        return None
    try:
        return dt.date.fromisoformat(m.group(1))
    except ValueError:
        return None


def compute_retention_plan(
    snapshots: list[tuple[str, bool]],
    keep_daily: int = 7,
    keep_weekly: int = 4,
) -> tuple[list[str], list[str]]:
    """Given [(snapshot_id, is_pinned), ...], return (keep_sorted, delete_sorted).

    Groups by calendar day so multiple backups made on the same day never evict prior days:
    keeps every pinned snapshot, all snapshots from the most recent backup day, the newest
    snapshot of each of the remaining `keep_daily - 1` most recent distinct days, and the
    newest snapshot of up to `keep_weekly` distinct older ISO weeks.
    """
    dated: list[tuple[dt.date, str, bool]] = []
    for name, pinned in snapshots:
        d = _parse_snapshot_date(name)
        if d is not None:
            dated.append((d, name, pinned))
    dated.sort(key=lambda x: (x[0], x[1]), reverse=True)

    keep: set[str] = {name for _, name, pinned in dated if pinned}

    by_day: dict[dt.date, list[str]] = {}
    for d, name, _ in dated:
        by_day.setdefault(d, []).append(name)

    distinct_days = sorted(by_day.keys(), reverse=True)
    if distinct_days and keep_daily > 0:
        # Keep every backup made on the latest calendar day, plus the newest backup of each
        # of the preceding `keep_daily - 1` distinct calendar days.
        keep.update(by_day[distinct_days[0]])
        for d in distinct_days[1:keep_daily]:
            keep.add(by_day[d][0])

    weekly_seen: set[tuple[int, int]] = set()
    weekly_kept = 0
    for d in distinct_days[max(0, keep_daily):]:
        iso = (d.isocalendar().year, d.isocalendar().week)
        if iso not in weekly_seen and weekly_kept < keep_weekly:
            weekly_seen.add(iso)
            keep.add(by_day[d][0])
            weekly_kept += 1

    all_names = [name for _, name, _ in dated]
    return sorted(keep), sorted(set(all_names) - keep)


def prune_snapshots(
    dest: pathlib.Path,
    store_id: str,
    *,
    keep_daily: int,
    keep_weekly: int,
    dry_run: bool = False,
    pinned_dest: PinnedDestination | None = None,
) -> tuple[list[str], list[str]]:
    """Safe lstat-only pruning: touches ONLY verified snapshots matching store_id, never pinned ones."""
    if pinned_dest is not None:
        pinned_dest.verify()

    snaps: list[tuple[str, bool]] = []
    for p in sorted(dest.iterdir(), key=lambda x: x.name):
        owned, manifest = is_owned_snapshot_dir(p, store_id)
        if not owned or manifest is None:
            continue
        snaps.append((p.name, bool(manifest.get("pinned"))))

    keep_list, del_list = compute_retention_plan(snaps, keep_daily=keep_daily, keep_weekly=keep_weekly)
    for name in del_list:
        if pinned_dest is not None:
            pinned_dest.verify()
        target = dest / name
        st = os.lstat(target)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            continue
        owned, manifest = is_owned_snapshot_dir(target, store_id)
        if not owned or manifest is None or manifest.get("pinned"):
            continue
        if not dry_run:
            shutil.rmtree(target)
    return keep_list, del_list


def sanitize_restored_settings(
    settings_path: pathlib.Path,
    *,
    keep_endpoints: bool = False,
) -> dict[str, Any]:
    """Harden restored state/settings.json against untrusted snapshots.

    Drops untrusted `models.*` endpoints and `backup.*` paths unless `keep_endpoints=True`,
    saving dropped entries into `restored-settings-review.json` (0600) for explicit user review.
    Validates remaining `store.*` integer settings.
    """
    if not settings_path.is_file() or settings_path.is_symlink():
        return {"dropped_keys": [], "kept_keys": []}

    try:
        data = json.loads(settings_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BackupError("verification_failed", f"Restored settings.json is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise BackupError("verification_failed", "Restored settings.json is not a JSON object.")

    values = data.get("values")
    changed = data.get("changed")
    if not isinstance(values, dict):
        values = {}
    if not isinstance(changed, dict):
        changed = {}

    allowed_store_bounds: dict[str, tuple[int | None, int | None, tuple[str, ...], bool]] = {
        "store.model_call_cap": (1, None, (), False),
        "store.search_call_cap": (1, None, (), True),
        "store.nightly_poke_max": (0, None, (), False),
        "store.pass.every": (1, None, ("off",), False),
        "store.pass.nightly_hour": (0, 23, ("off",), False),
    }

    dropped: dict[str, Any] = {}
    kept: dict[str, Any] = {}
    for k, v in list(values.items()):
        if k.startswith("backup.") or (k.startswith("models.") and not keep_endpoints):
            dropped[k] = v
            continue
        if k in allowed_store_bounds:
            lo, hi, also, nullable = allowed_store_bounds[k]
            valid = False
            if v is None and nullable:
                valid = True
            elif isinstance(v, str) and v in also:
                valid = True
            elif isinstance(v, int) and not isinstance(v, bool):
                if (lo is None or v >= lo) and (hi is None or v <= hi):
                    valid = True
            if valid:
                kept[k] = v
            else:
                dropped[k] = v
        elif k.startswith("models.") and keep_endpoints:
            kept[k] = v
        else:
            dropped[k] = v

    if dropped:
        review_path = settings_path.parent / "restored-settings-review.json"
        fd = os.open(review_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "note": "These model endpoints and backup settings were withheld during restore for safety. Review and re-apply in Settings if desired.",
                        "withheld": dropped,
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n"
            )

    cleaned_changed = {k: v for k, v in changed.items() if k in kept}
    data["values"] = kept
    data["changed"] = cleaned_changed
    tmp = settings_path.parent / f".settings.json.tmp.{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(data, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, settings_path)
    return {"dropped_keys": sorted(dropped.keys()), "kept_keys": sorted(kept.keys())}


_SENSITIVE_QUERY_SUBSTRINGS: tuple[str, ...] = (
    "key",
    "token",
    "secret",
    "sig",
    "password",
    "passwd",
    "pwd",
    "auth",
    "credential",
    "code",
    "jwt",
    "bearer",
    "session",
    "sas",
)
_OPAQUE_SECRET_VALUE_RE = re.compile(r"^[A-Za-z0-9_+/\-=]{32,}$")
_MODEL_SETTING_URL_RE = re.compile(r"^models\.[A-Za-z0-9_.-]{1,64}\.url$")
_URL_SECRET_REASONS: dict[str, str] = {
    "url_userinfo": "embedded username or password",
    "url_fragment": "URL fragment",
    "url_credential_query": "credential-like query parameter",
    "url_opaque_query_value": "long opaque query value",
    "url_unnamed_query": "unnamed query parameter",
    "malformed_url": "malformed URL",
}


def _classify_sensitive_query(query: str) -> str | None:
    """Return a fixed reason code when a URL query string carries a credential-like parameter
    name, an unnamed parameter, or a long opaque secret-like value (>=32 token chars)."""
    for segment in query.split("&"):
        if not segment:
            continue
        if "=" not in segment:
            return "url_unnamed_query"
        raw_name, raw_val = segment.split("=", 1)
        norm_name = urllib.parse.unquote_plus(raw_name).strip().lower().replace("-", "").replace("_", "")
        if not norm_name or any(sub in norm_name for sub in _SENSITIVE_QUERY_SUBSTRINGS):
            return "url_credential_query"
        decoded_val = urllib.parse.unquote_plus(raw_val).strip()
        if _OPAQUE_SECRET_VALUE_RE.fullmatch(decoded_val):
            return "url_opaque_query_value"
    return None


def _format_url_secret_error(url_secret_hits: list[str]) -> str:
    """Build a plain-English secret_detected message naming only validated `models.<name>.url`
    settings and fixed reason descriptions (never URLs or secret values)."""
    details: list[str] = []
    for hit in url_secret_hits:
        parts = hit.split(":")
        if len(parts) >= 3:
            setting_url = parts[1]
            reason_code = parts[2]
            if _MODEL_SETTING_URL_RE.fullmatch(setting_url):
                reason = _URL_SECRET_REASONS.get(reason_code, "credential-like URL")
                entry = f"{setting_url} ({reason})"
                if entry not in details:
                    details.append(entry)
    if details:
        return (
            "Backup stopped because model address setting(s) appear to contain credentials: "
            f"{', '.join(sorted(details))}. Store API keys in an environment variable instead of the URL."
        )
    return ERROR_MESSAGES["secret_detected"]


def scan_endpoint_urls_for_secrets(text: str, label: str) -> list[str]:
    """Flag endpoint URLs in settings JSON that carry userinfo, fragments, malformed syntax,
    credential-like query parameters, or long opaque query values while allowing benign
    parameters such as `api-version`."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []
    if not isinstance(data, dict):
        return []

    url_entries: list[tuple[str, Any]] = []
    values = data.get("values")
    if isinstance(values, dict):
        for key, val in values.items():
            if isinstance(key, str) and key.startswith("models.") and isinstance(val, dict):
                url_entries.append((f"{label}:{key}.url", val.get("url")))

    hits: list[str] = []
    for entry_label, raw_url in url_entries:
        if not isinstance(raw_url, str) or not raw_url.strip():
            continue
        try:
            parsed = urllib.parse.urlsplit(raw_url.strip())
        except ValueError:
            hits.append(f"{entry_label}:malformed_url")
            continue
        if parsed.username is not None or parsed.password is not None:
            hits.append(f"{entry_label}:url_userinfo")
        elif parsed.fragment:
            hits.append(f"{entry_label}:url_fragment")
        elif parsed.query:
            reason = _classify_sensitive_query(parsed.query)
            if reason is not None:
                hits.append(f"{entry_label}:{reason}")
    return hits


def _uuid7_str() -> str:
    ms = time.time_ns() // 1_000_000
    n = (ms & ((1 << 48) - 1)) << 80
    n |= 0x7 << 76
    n |= secrets.randbits(12) << 64
    n |= 0b10 << 62
    n |= secrets.randbits(62)
    h = f"{n:032x}"
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


def _reanchor_flush_log(
    target_bucket: str,
    opts: dict[str, str],
    present_home_tables: tuple[str, ...] = HOME_TABLES,
) -> dict[str, int]:
    import lance
    import pyarrow as pa

    versions: dict[str, int] = {}
    for ht in present_home_tables:
        ds = lance.dataset(f"s3://{target_bucket}/{NAMESPACE}/{ht}", storage_options=opts)
        versions[ht] = int(ds.version)

    fl_uri = f"s3://{target_bucket}/{NAMESPACE}/flush_log"
    fl_ds = lance.dataset(fl_uri, storage_options=opts)
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
    row = {
        "flush_id": _uuid7_str(),
        "started": now_iso,
        "finished": now_iso,
        "version": json.dumps(versions, separators=(",", ":"), sort_keys=True),
        "landed": '{"beats":0,"edges":0,"nodes":0,"removed_edges":0,"removed_nodes":0,"tiles":0,"vectors":0}',
        "checked_in": 0,
        "missed": "[]",
        "left": "[]",
    }
    tbl = pa.Table.from_pylist([row], schema=fl_ds.schema)
    lance.write_dataset(tbl, fl_uri, mode="append", storage_options=opts)
    return versions


def _upload_pooled_s3_objects(
    s3_objects: list[dict[str, Any]],
    pool_dir: pathlib.Path,
    target_assets_bucket: str,
    s3_client: Any = None,
) -> int:
    from botocore.exceptions import ClientError

    if not s3_objects:
        return 0
    s3 = s3_client if s3_client is not None else _boto3_s3()
    try:
        s3.head_bucket(Bucket=target_assets_bucket)
    except ClientError:
        try:
            s3.create_bucket(Bucket=target_assets_bucket)
        except ClientError as e:
            if str(e.response.get("Error", {}).get("Code", "")) not in ("BucketAlreadyOwnedByYou", "BucketAlreadyExists"):
                raise

    uploaded = 0
    for obj in s3_objects:
        src = pool_dir / _validate_tar_member_relpath(obj["pool_rel"])
        if not src.is_file() or src.is_symlink():
            raise BackupError("verification_failed", f"Missing pooled attachment: {obj['pool_rel']}")
        with src.open("rb") as f:
            s3.put_object(
                Bucket=target_assets_bucket,
                Key=obj["s3_key"],
                Body=f,
                ContentType=obj.get("mime") or "application/octet-stream",
                Metadata={"kind": obj.get("kind") or "file", "sha256": obj["sha256"]},
            )
        uploaded += 1
    return uploaded


def _restore_allowlisted_state_tree(state_root: pathlib.Path, rs_dir: pathlib.Path) -> list[str]:
    """Move ONLY explicitly allowlisted state items into rs_dir, verifying pending asset SHA-256s."""
    restored: list[str] = []
    for rel_str in STATE_ALLOWLIST:
        rel_parts = pathlib.PurePosixPath(rel_str).parts
        src = state_root.joinpath(*rel_parts)
        try:
            walk = state_root
            for part in rel_parts:
                walk = walk / part
                wst = os.lstat(walk)
                if stat.S_ISLNK(wst.st_mode):
                    raise BackupError("verification_failed", "Restored state archive contained an unexpected symlink.")
            st = os.lstat(src)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode) or is_forbidden_filename(rel_str):
            continue

        dst = rs_dir.joinpath(*rel_parts)
        dst.parent.mkdir(parents=True, exist_ok=True)
        _try_chmod(dst.parent, 0o700)

        if rel_str == "assets/pending":
            if not stat.S_ISDIR(st.st_mode):
                raise BackupError("verification_failed", "Restored assets/pending entry is not a directory.")
            dst.mkdir(parents=True, exist_ok=True)
            _try_chmod(dst, 0o700)
            for child in sorted(src.iterdir(), key=lambda p: p.name):
                cst = os.lstat(child)
                if stat.S_ISLNK(cst.st_mode) or not stat.S_ISREG(cst.st_mode):
                    raise BackupError("verification_failed", f"Disallowed pending attachment entry: {child.name!r}")
                if PENDING_ASSET_FILE_RE.fullmatch(child.name) is None:
                    raise BackupError("verification_failed", f"Unexpected pending attachment filename: {child.name!r}")
                if child.name.endswith(".bin"):
                    expected_sha = child.name[:-4].lower()
                    actual_sha = sha256_file(child)
                    if actual_sha != expected_sha:
                        raise BackupError(
                            "verification_failed",
                            f"Pending attachment checksum mismatch for {child.name}.",
                        )
                target = dst / child.name
                if target.exists():
                    target.unlink()
                shutil.move(str(child), str(target))
                _try_chmod(target, 0o600)
                restored.append(f"assets/pending/{child.name}")
            continue

        if dst.exists():
            if dst.is_dir():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        shutil.move(str(src), str(dst))
        restored.append(rel_str)
    return restored


def _restore_s3_native_assets(
    snap_dir: pathlib.Path,
    assets_manifest: dict[str, Any],
    pool_dir: pathlib.Path,
    target_bucket: str,
    target_assets_bucket: str,
    opts: dict[str, str],
    local_work: pathlib.Path,
) -> int:
    import lance

    arc = _safe_snapshot_subpath(snap_dir, assets_manifest["assets_archive"])
    tar_zst_safe_extract(arc, local_work)
    local_tbl = local_work / "assets.lance"
    local_ds = lance.dataset(str(local_tbl))
    n_rows = _stream_lance_copy(local_ds, f"s3://{target_bucket}/{NAMESPACE}/assets", out_storage_options=opts, batch_size=2048)
    shutil.rmtree(local_tbl)

    _upload_pooled_s3_objects(assets_manifest.get("s3_objects", []), pool_dir, target_assets_bucket)
    return n_rows


def _reconstruct_inline_assets_to_s3(
    assets_manifest: dict[str, Any],
    pool_dir: pathlib.Path,
    target_bucket: str,
    opts: dict[str, str],
    local_work: pathlib.Path,
) -> int:
    import lance
    import pyarrow as pa

    uri = f"s3://{target_bucket}/{NAMESPACE}/assets"
    key_counts: dict[str, int] = assets_manifest["key_counts"]
    total_expected = int(assets_manifest["total_rows"])
    shards: list[str] = assets_manifest["shards"]

    if total_expected == 0:
        fields = []
        for c in assets_manifest["columns"]:
            pa_ty = {"string": pa.string(), "int64": pa.int64(), "binary": pa.binary(), "bool": pa.bool_()}.get(
                c["type"], pa.string()
            )
            fields.append(pa.field(c["name"], pa_ty, nullable=c["nullable"]))
        empty = pa.Table.from_pylist([], schema=pa.schema(fields))
        lance.write_dataset(empty, uri, mode="create", storage_options=opts)
        return 0

    first = True
    written_total = 0
    seen_keys: set[str] = set()
    for shard_file in shards:
        shard_path = pool_dir / _validate_tar_member_relpath(shard_file)
        shard_base = shard_file.removesuffix(".tar.zst")
        extract_dir = local_work / "assets-extract"
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        tar_zst_safe_extract(shard_path, extract_dir)
        ds = lance.dataset(str(extract_dir / shard_base))
        schema = ds.schema

        def gen():
            nonlocal written_total
            for batch in ds.to_batches(batch_size=32):
                b_shas = batch.column("sha256").to_pylist()
                b_kinds = batch.column("kind").to_pylist()
                b_mimes = batch.column("mime").to_pylist()
                idx_list: list[int] = []
                for i, (s, k, m) in enumerate(zip(b_shas, b_kinds, b_mimes)):
                    ck = f"{s}|{k}|{m}"
                    cnt = key_counts.get(ck, 0)
                    if cnt > 0 and ck not in seen_keys:
                        seen_keys.add(ck)
                        for _ in range(cnt):
                            idx_list.append(i)
                if idx_list:
                    sub = batch.take(pa.array(idx_list, type=pa.int32()))
                    written_total += sub.num_rows
                    yield sub

        reader = pa.RecordBatchReader.from_batches(schema, gen())
        lance.write_dataset(reader, uri, mode="create" if first else "append", storage_options=opts)
        first = False
        shutil.rmtree(extract_dir)

    if written_total != total_expected:
        raise BackupError("verification_failed", f"Restored attachment count mismatch ({written_total} != {total_expected}).")
    return written_total


def _wait_for_flush_idle(base_url: str, timeout_s: int = 90) -> None:
    deadline = time.time() + timeout_s
    url = base_url.rstrip("/") + "/queue"
    while True:
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                data = json.loads(r.read().decode("utf-8"))
        except Exception:
            return
        busy = [
            s["stage"]
            for s in data.get("stages", [])
            if s.get("running", 0) > 0 and s.get("stage") in ("intake", "flush", "maintain")
        ]
        if not busy or time.time() >= deadline:
            return
        time.sleep(2)


def cmd_init(a: argparse.Namespace) -> None:
    os.umask(0o077)
    store_id = resolve_store_id(a.store_id, a.state_dir or None, a.source or os.environ.get("S3_BUCKET") or "")
    if not store_id:
        raise BackupError("store_unreachable", "Provide --store-id, --state-dir, or --source when initializing a backup folder.")
    ctx = PathContext.from_env(
        state_dir=a.state_dir or None,
        spike_dir=a.spike_dir or None,
        live_data_dir=a.live_data_dir or None,
    )
    dest = validate_destination_path(a.dest, ctx)
    created, marker_path = ensure_claimed_destination(dest, store_id, require_marker=False)
    emit("done", destination=str(dest), store_id=store_id, created=created, marker=str(marker_path))


def _resolve_backup_lock_path(state_dir: str, lock_file: str) -> pathlib.Path | None:
    """Resolve backup.lock path, refusing a mismatched --lock-file when --state-dir is provided."""
    expected = (pathlib.Path(state_dir).resolve() / LOCK_FILENAME) if state_dir else None
    if lock_file:
        given = pathlib.Path(lock_file).resolve()
        if expected is not None and given != expected:
            raise BackupError(
                "invalid_destination",
                f"--lock-file ({given}) must match <state-dir>/{LOCK_FILENAME} ({expected}) when --state-dir is set.",
            )
        return given
    return expected


def cmd_create(a: argparse.Namespace) -> None:
    import lance

    os.umask(0o077)
    t0 = time.time()
    source_bucket = a.source or os.environ.get("S3_BUCKET") or ""
    if not source_bucket:
        raise BackupError("store_unreachable", "Source store bucket was not provided.")
    store_id = resolve_store_id(a.store_id, a.state_dir or None, source_bucket)

    ctx = PathContext.from_env(
        state_dir=a.state_dir or None,
        spike_dir=a.spike_dir or None,
        live_data_dir=a.live_data_dir or None,
    )
    emit("stage", stage="preflight", percent=2, detail="Validating backup destination and free space...")
    dest = validate_destination_path(a.dest, ctx)

    lock_path = _resolve_backup_lock_path(a.state_dir, a.lock_file)
    lock_cm = acquire_backup_lock(lock_path) if lock_path is not None else contextlib.nullcontext()

    with lock_cm:
        require_marker = True if a.require_marker else (not bool(a.init))
        _, marker_path = ensure_claimed_destination(dest, store_id, require_marker=require_marker)
        with PinnedDestination(dest) as pinned_dest:
            # Only clean up stale staging/work artifacts when backup.lock is actually held.
            if lock_path is not None:
                recover_stale_artifacts(dest, store_id, pinned_dest)
            check_free_space(
                dest,
                store_id,
                state_dir=pathlib.Path(a.state_dir) if a.state_dir else None,
                live_data_dir=pathlib.Path(a.live_data_dir) if a.live_data_dir else None,
                same_fs_min_free_gib=a.same_fs_min_free_gib,
            )

            staging_root = dest / STAGING_DIRNAME
            staging_root.mkdir(parents=True, exist_ok=True)
            _try_chmod(staging_root, 0o700)
            pool_dir = dest / "assets-pool"
            pool_dir.mkdir(parents=True, exist_ok=True)
            _try_chmod(pool_dir, 0o700)

            run_uuid = uuid.uuid4().hex[:12]
            stage_dir = staging_root / run_uuid
            (stage_dir / "tables").mkdir(parents=True, exist_ok=False)
            permissions_enforced = probe_permissions_enforced(stage_dir, marker_path)
            if not permissions_enforced:
                emit(
                    "warning",
                    code="permissions_not_enforced",
                    message="This drive does not enforce private permissions; anyone with access to the drive can read this unencrypted backup.",
                )

            wr = _work_root()
            if wr is not None:
                try:
                    wr_free = shutil.disk_usage(wr).free
                    if wr_free < 2 * 1024 * 1024 * 1024:
                        raise BackupError(
                            "insufficient_space",
                            f"Not enough temporary local disk space ({wr_free / 1024**3:.1f} GiB free; at least 2.0 GiB required to stage tables).",
                        )
                except BackupError:
                    raise
                except OSError:
                    pass
            local_work = pathlib.Path(
                tempfile.mkdtemp(prefix=f"pioneer-backup-{_store_id_slug(store_id)}-{run_uuid}-", dir=wr)
            )

            def cleanup() -> None:
                shutil.rmtree(local_work, ignore_errors=True)
                if stage_dir.exists():
                    shutil.rmtree(stage_dir, ignore_errors=True)

            def on_sig(signum: int, _frame: Any) -> None:
                cleanup()
                raise SystemExit(128 + signum)

            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, on_sig)

            try:
                if a.base_url:
                    _wait_for_flush_idle(a.base_url)

                opts = s3_opts()
                now = dt.datetime.now().astimezone()
                stamp = now.strftime("%Y%m%d-%H%M%S")
                if a.date:
                    if SNAPSHOT_ID_RE.fullmatch(a.date) is None:
                        raise BackupError(
                            "invalid_destination",
                            "Snapshot date must match YYYY-MM-DD or YYYY-MM-DD-HHMMSS.",
                        )
                    snap_id = a.date
                else:
                    snap_id, _ = choose_snapshot_id(dest, store_id, now)

                # Wait for any save already in flight (`flush`/`save_all` holding save.lock) to finish
                # writing rows or restoring its spool before packing state and pinning tables.
                state_dir_path = pathlib.Path(a.state_dir) if a.state_dir else None
                if state_dir_path is not None:
                    if not state_dir_path.is_dir():
                        raise BackupError("store_unreachable", "Configured state folder is missing.")
                    wait_for_active_saves(state_dir_path / SAVE_LOCK_FILENAME)

                # Capture local state (assets/pending + spool) and pending S3 objects BEFORE pinning
                # source tables so a concurrent save can never move items out from under the snapshot.
                emit("stage", stage="state", percent=6, detail="Archiving non-secret local state and pending attachments...")
                state_meta: dict[str, Any] | None = None
                pre_pending_s3: list[dict[str, Any]] = []
                pre_pending_shas: set[str] = set()
                if state_dir_path is not None:
                    state_arc = stage_dir / "state.tar.zst"
                    packed_files = pack_state_allowlist(state_dir_path, state_arc, level=3)
                    state_meta = {
                        "archive": "state.tar.zst",
                        "archive_bytes": state_arc.stat().st_size,
                        "archive_sha256": sha256_file(state_arc),
                        "files": sorted(packed_files),
                    }
                    pre_pending_s3 = _sync_pending_s3_assets(
                        state_dir_path, source_bucket, a.assets_bucket or None, pool_dir, pre_pending_shas
                    )

                emit("stage", stage="pin", percent=12, detail="Pinning consistent read-only snapshot versions...")
                c_st, c_body = catalog_call("GET", f"/v1/namespace/{source_bucket}${NAMESPACE}/table/list")
                if c_st != 200 or not isinstance(c_body, dict):
                    raise BackupError(
                        "store_unreachable",
                        "Could not read the Memory table catalog.",
                        detail=sanitize_error_detail(f"catalog table/list status={c_st}"),
                    )
                catalog_tables = {str(t).rsplit("$", 1)[-1] for t in c_body.get("tables", [])}
                prev_present = _previous_present_tables(dest, store_id)
                pinned, manifest_tables, absent_tables = _pin_source_tables(
                    source_bucket,
                    opts,
                    catalog_tables,
                    prev_present,
                    open_dataset=lance.dataset,
                    allow_missing_previous=bool(a.allow_missing_previous_tables),
                )

                hb_summary = _read_hot_buffer_summary(pinned["hot_buffer"]) if "hot_buffer" in pinned else {"total": 0, "ready": 0, "unready": 0}
                raw_max_seq = _read_raw_max_seq(pinned["raw"]) if "raw" in pinned else None
                total_rows = sum(v["rows"] for v in manifest_tables.values())

                emit("stage", stage="assets", percent=18, detail="Syncing deduplicated attachments...")
                pinned_dest.verify()
                if "assets" in pinned:
                    assets_cols = set(pinned["assets"].schema.names)
                    if "s3_key" in assets_cols and "data" not in assets_cols:
                        assets_manifest = _sync_s3_native_assets_pool(
                            pinned["assets"],
                            source_bucket,
                            a.assets_bucket or None,
                            pool_dir,
                            stage_dir,
                            local_work,
                            state_dir=state_dir_path,
                        )
                        if pre_pending_s3:
                            by_sha = {o["sha256"]: o for o in assets_manifest.get("s3_objects", [])}
                            for o in pre_pending_s3:
                                by_sha.setdefault(o["sha256"], o)
                            assets_manifest["s3_objects"] = sorted(by_sha.values(), key=lambda r: r["sha256"])
                            assets_manifest["unique_keys"] = len(by_sha)
                            write_sha256sums(pool_dir)
                        manifest_tables["assets"]["storage"] = "s3_native"
                        manifest_tables["assets"]["archive"] = assets_manifest["assets_archive"]
                    else:
                        assets_manifest = _sync_inline_assets_pool(pinned["assets"], pool_dir, staging_root, local_work, stamp)
                        if pre_pending_s3:
                            assets_manifest["s3_objects"] = sorted(pre_pending_s3, key=lambda r: r["sha256"])
                            write_sha256sums(pool_dir)
                        manifest_tables["assets"]["storage"] = "assets-pool"
                        manifest_tables["assets"]["shards"] = assets_manifest["shards"]
                    assets_manifest["present"] = True
                else:
                    assets_manifest = {
                        "present": False,
                        "total_rows": 0,
                        "unique_keys": len(pre_pending_s3),
                        "shards": [],
                        "key_counts": {},
                        "s3_objects": sorted(pre_pending_s3, key=lambda r: r["sha256"]),
                    }
                    # Ensure pool SHA256SUMS exists cleanly even if no assets table exists yet.
                    idx_path = pool_dir / "index.json"
                    if not idx_path.is_file():
                        idx_path.write_text(json.dumps({"version": 1, "keys": {}, "shards": {}}, indent=2) + "\n", encoding="utf-8")
                    write_sha256sums(pool_dir)

                assets_manifest_path = stage_dir / "assets_manifest.json"
                assets_manifest_text = json.dumps(assets_manifest, indent=2, sort_keys=True) + "\n"
                assets_manifest_path.write_text(assets_manifest_text, encoding="utf-8")
                _try_chmod(assets_manifest_path, 0o600)

                present_non_asset = [t for t in NON_ASSET_TABLES if t in pinned]
                for idx, t in enumerate(present_non_asset):
                    pct = 22 + int((idx / max(1, len(present_non_asset))) * 64)
                    emit("stage", stage="tables", percent=pct, detail=f"Archiving table {t} ({idx + 1}/{len(present_non_asset)})...")
                    pinned_dest.verify()
                    local_tbl = local_work / f"{t}.lance"
                    _stream_lance_copy(pinned[t], str(local_tbl), out_storage_options=None, batch_size=2048)
                    got_ds = lance.dataset(str(local_tbl))
                    if got_ds.count_rows() != manifest_tables[t]["rows"]:
                        raise BackupError("verification_failed", f"Exported row count mismatch on {t}.")
                    if schema_fingerprint(got_ds.schema) != manifest_tables[t]["schema_sha256"]:
                        raise BackupError("verification_failed", f"Exported schema mismatch on {t}.")
                    out_arc = stage_dir / "tables" / f"{t}.lance.tar.zst"
                    tar_zst_create_dir(local_tbl, f"{t}.lance", out_arc, level=3)
                    shutil.rmtree(local_tbl)
                    manifest_tables[t]["archive"] = f"tables/{t}.lance.tar.zst"
                    manifest_tables[t]["archive_bytes"] = out_arc.stat().st_size
                    manifest_tables[t]["archive_sha256"] = sha256_file(out_arc)

                pool_sums_sha = sha256_file(pool_dir / "SHA256SUMS")
                manifest: dict[str, Any] = {
                    "format_version": 2,
                    "store_id": store_id,
                    "snapshot_id": snap_id,
                    "date": snap_id[:10],
                    "created_at": now.isoformat(timespec="seconds"),
                    "source_bucket": source_bucket,
                    "source_namespace": NAMESPACE,
                    "pinned": a.pin or None,
                    "permissions_enforced": permissions_enforced,
                    "total_rows": total_rows,
                    "raw_max_seq": raw_max_seq,
                    "hot_buffer_summary": hb_summary,
                    "assets_pool_sha256sums": pool_sums_sha,
                    "absent_tables": sorted(absent_tables),
                    "tables": manifest_tables,
                    "state": state_meta,
                }
                manifest_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
                (stage_dir / "MANIFEST.json").write_text(manifest_text, encoding="utf-8")
                _try_chmod(stage_dir / "MANIFEST.json", 0o600)

                recovery_text = render_recovery_md(manifest)
                (stage_dir / "RECOVERY.md").write_text(recovery_text, encoding="utf-8")
                _try_chmod(stage_dir / "RECOVERY.md", 0o600)

                secret_hits: list[str] = []
                url_secret_hits: list[str] = []
                secret_hits.extend(scan_text_for_secrets(manifest_text, "MANIFEST.json"))
                secret_hits.extend(scan_text_for_secrets(recovery_text, "RECOVERY.md"))
                secret_hits.extend(scan_text_for_secrets(assets_manifest_text, "assets_manifest.json"))
                if state_meta is not None:
                    secret_hits.extend(scan_archive_names_for_secrets(stage_dir / "state.tar.zst"))
                    sf = state_dir_path / "settings.json" if state_dir_path is not None else None
                    if sf is not None and sf.is_file() and not sf.is_symlink():
                        sf_text = sf.read_text(encoding="utf-8", errors="replace")
                        secret_hits.extend(scan_text_for_secrets(sf_text, "state/settings.json"))
                        url_secret_hits = scan_endpoint_urls_for_secrets(sf_text, "state/settings.json")
                        secret_hits.extend(url_secret_hits)
                if secret_hits:
                    if url_secret_hits:
                        raise BackupError("secret_detected", message=_format_url_secret_error(url_secret_hits))
                    raise BackupError("secret_detected")

                write_sha256sums(stage_dir)

                emit("stage", stage="verify", percent=90, detail="Verifying staged snapshot checksums and archives...")
                pinned_dest.verify()
                _verify_snapshot(stage_dir, pool_dir, deep=False)

                emit("stage", stage="publish", percent=96, detail="Publishing verified snapshot...")
                pinned_dest.verify()
                final_dir = dest / snap_id
                if final_dir.exists():
                    snap_id = now.strftime("%Y-%m-%d-%H%M%S")
                    if (dest / snap_id).exists():
                        snap_id = f"{snap_id}-{secrets.token_hex(2)}"
                    final_dir = dest / snap_id
                os.replace(stage_dir, final_dir)

                top_rec_tmp = staging_root / f"RECOVERY-{run_uuid}.md"
                top_rec_tmp.write_text(recovery_text, encoding="utf-8")
                _try_chmod(top_rec_tmp, 0o600)
                os.replace(top_rec_tmp, dest / "RECOVERY.md")

                if a.prune:
                    emit("stage", stage="prune", percent=98, detail="Applying snapshot retention policy...")
                    prune_snapshots(
                        dest,
                        store_id,
                        keep_daily=a.keep_daily,
                        keep_weekly=a.keep_weekly,
                        dry_run=False,
                        pinned_dest=pinned_dest,
                    )

                snap_bytes = dir_size_bytes(final_dir)
                elapsed = round(time.time() - t0, 1)
                emit(
                    "done",
                    snapshot_id=snap_id,
                    size_bytes=snap_bytes,
                    tables=len(pinned),
                    total_rows=total_rows,
                    verified=True,
                    permissions_enforced=permissions_enforced,
                    seconds=elapsed,
                )
            finally:
                cleanup()


def cmd_verify(a: argparse.Namespace) -> None:
    snap_dir = pathlib.Path(a.snapshot).resolve()
    pool_dir = pathlib.Path(a.assets_pool).resolve() if a.assets_pool else snap_dir.parent / "assets-pool"
    manifest = _verify_snapshot(snap_dir, pool_dir, deep=a.deep)
    emit(
        "done",
        snapshot_id=manifest.get("snapshot_id", snap_dir.name),
        tables=len(manifest.get("tables", {})),
        total_rows=manifest.get("total_rows", 0),
        verified=True,
        deep=bool(a.deep),
    )


def _prepare_empty_restore_target(target: str) -> None:
    """Ensure target bucket and `$lance` namespace exist and contain no tables.

    SeaweedFS returns 200 `{"tables": []}` for table/list even when the bucket or
    namespace has not been created yet, so always issue idempotent namespace creates
    (tolerating 409 for pre-created empty buckets) after verifying no tables exist.
    """
    t_st, t_body = catalog_call("GET", f"/v1/namespace/{target}${NAMESPACE}/table/list")
    if t_st == 200 and isinstance(t_body, dict):
        existing_tables = t_body.get("tables", [])
        if existing_tables:
            raise BackupError(
                "backup_failed",
                f"Target bucket {target!r} already contains {len(existing_tables)} table(s). Restore into an empty bucket.",
            )

    for ns in (target, f"{target}${NAMESPACE}"):
        c_st, _ = catalog_call("POST", f"/v1/namespace/{ns}/create")
        if c_st not in (200, 201, 409):
            raise BackupError("store_unreachable", f"Could not prepare restore namespace {ns} ({c_st}).")


def cmd_restore(a: argparse.Namespace) -> None:
    import lance

    os.umask(0o077)
    snap_dir = pathlib.Path(a.snapshot).resolve()
    pool_dir = pathlib.Path(a.assets_pool).resolve() if a.assets_pool else snap_dir.parent / "assets-pool"
    target = a.target_bucket
    target_assets = a.target_assets_bucket or os.environ.get("S3_ASSETS_BUCKET") or f"{target}-assets"

    emit("stage", stage="verify", percent=5, detail="Verifying snapshot checksums before restore...")
    manifest = _verify_snapshot(snap_dir, pool_dir, deep=False)
    assets_manifest = json.loads((snap_dir / "assets_manifest.json").read_text(encoding="utf-8"))

    opts = s3_opts()
    _prepare_empty_restore_target(target)

    local_work = pathlib.Path(tempfile.mkdtemp(prefix=f"pioneer-restore-{uuid.uuid4().hex[:8]}-", dir=_work_root()))
    t0 = time.time()
    try:
        present_non_asset = [t for t in NON_ASSET_TABLES if manifest["tables"][t].get("present", True)]
        for idx, t in enumerate(present_non_asset):
            pct = 10 + int((idx / max(1, len(present_non_asset))) * 65)
            emit("stage", stage="tables", percent=pct, detail=f"Restoring table {t} ({idx + 1}/{len(present_non_asset)})...")
            arc = _safe_snapshot_subpath(snap_dir, manifest["tables"][t]["archive"])
            tar_zst_safe_extract(arc, local_work)
            local_tbl = local_work / f"{t}.lance"
            local_ds = lance.dataset(str(local_tbl))
            st, _ = catalog_call("POST", f"/v1/table/{target}${NAMESPACE}${t}/declare")
            if st not in (200, 201, 409):
                raise BackupError("store_unreachable", f"Could not declare table {t} ({st}).")
            _stream_lance_copy(local_ds, f"s3://{target}/{NAMESPACE}/{t}", out_storage_options=opts, batch_size=2048)
            shutil.rmtree(local_tbl)

        assets_present = manifest["tables"]["assets"].get("present", True) and assets_manifest.get("present", True)
        if assets_present:
            emit("stage", stage="assets", percent=78, detail="Restoring attachments...")
            st, _ = catalog_call("POST", f"/v1/table/{target}${NAMESPACE}$assets/declare")
            if st not in (200, 201, 409):
                raise BackupError("store_unreachable", f"Could not declare assets table ({st}).")
            if assets_manifest.get("storage") == "s3_native":
                _restore_s3_native_assets(snap_dir, assets_manifest, pool_dir, target, target_assets, opts, local_work)
            else:
                _reconstruct_inline_assets_to_s3(assets_manifest, pool_dir, target, opts, local_work)
                if assets_manifest.get("s3_objects"):
                    _upload_pooled_s3_objects(assets_manifest["s3_objects"], pool_dir, target_assets)
        elif assets_manifest.get("s3_objects"):
            emit("stage", stage="assets", percent=78, detail="Restoring pending attachments...")
            _upload_pooled_s3_objects(assets_manifest["s3_objects"], pool_dir, target_assets)

        present_all = [t for t in TABLES if manifest["tables"][t].get("present", True)]
        emit("stage", stage="parity", percent=88, detail=f"Verifying {len(present_all)}-table parity on restored store...")
        for t in present_all:
            exp = manifest["tables"][t]
            got_ds = lance.dataset(f"s3://{target}/{NAMESPACE}/{t}", storage_options=opts)
            if got_ds.count_rows() != exp["rows"]:
                raise BackupError("verification_failed", f"Restored row count mismatch on {t}.")
            if schema_fingerprint(got_ds.schema) != exp["schema_sha256"]:
                raise BackupError("verification_failed", f"Restored schema mismatch on {t}.")

        present_home = tuple(ht for ht in HOME_TABLES if manifest["tables"][ht].get("present", True))
        reanchored = (
            _reanchor_flush_log(target, opts, present_home_tables=present_home)
            if manifest["tables"]["flush_log"].get("present", True) and present_home
            else {}
        )

        settings_review: dict[str, Any] | None = None
        if a.restore_state and manifest.get("state"):
            emit("stage", stage="state", percent=95, detail="Restoring local state safely...")
            rs_dir = pathlib.Path(a.restore_state).resolve()
            rs_dir.mkdir(parents=True, exist_ok=True)
            _try_chmod(rs_dir, 0o700)
            extract_tmp = local_work / "state-extract"
            tar_zst_safe_extract(_safe_snapshot_subpath(snap_dir, manifest["state"]["archive"]), extract_tmp)
            state_root = extract_tmp / "state"
            if not state_root.is_dir():
                subdirs = [p for p in extract_tmp.iterdir() if p.is_dir() and not p.is_symlink()]
                state_root = subdirs[0] if len(subdirs) == 1 else extract_tmp
            # Sanitize inside the staging extract directory BEFORE moving anything into rs_dir so a
            # malformed snapshot can never leave unsanitized endpoints in the target state directory.
            settings_review = sanitize_restored_settings(
                state_root / "settings.json",
                keep_endpoints=bool(a.keep_restored_endpoints),
            )
            _restore_allowlisted_state_tree(state_root, rs_dir)
            review_src = state_root / "restored-settings-review.json"
            review_dst = rs_dir / "restored-settings-review.json"
            has_withheld = bool(settings_review and settings_review.get("dropped_keys"))
            if has_withheld and review_src.is_file() and not review_src.is_symlink():
                if review_dst.exists() or review_dst.is_symlink():
                    review_dst.unlink()
                shutil.move(str(review_src), str(review_dst))
                _try_chmod(review_dst, 0o600)
            elif review_dst.exists() or review_dst.is_symlink():
                review_dst.unlink()

        emit(
            "done",
            snapshot_id=manifest.get("snapshot_id", snap_dir.name),
            target_bucket=target,
            target_assets_bucket=target_assets,
            tables=len(present_all),
            total_rows=manifest.get("total_rows", 0),
            flush_log_reanchored=reanchored,
            settings_review=settings_review,
            seconds=round(time.time() - t0, 1),
        )
    finally:
        shutil.rmtree(local_work, ignore_errors=True)


def cmd_list(a: argparse.Namespace) -> None:
    dest = pathlib.Path(a.dest)
    store_id = a.store_id or None
    if not dest.is_dir() or dest.is_symlink():
        emit("done", destination=str(dest), snapshots=[], pool_bytes=0)
        return
    pool_b = dir_size_bytes(dest / "assets-pool")
    snaps: list[dict[str, Any]] = []
    for p in sorted(dest.iterdir(), key=lambda x: x.name, reverse=True):
        owned, m = is_owned_snapshot_dir(p, store_id)
        if not owned or m is None:
            continue
        snaps.append(
            {
                "id": p.name,
                "size_bytes": dir_size_bytes(p),
                "verified": True,
                "pinned": bool(m.get("pinned")),
                "created_at": m.get("created_at"),
                "total_rows": m.get("total_rows", 0),
                "permissions_enforced": m.get("permissions_enforced", True),
            }
        )
    emit("done", destination=str(dest), snapshots=snaps, pool_bytes=pool_b)


def cmd_prune(a: argparse.Namespace) -> None:
    store_id = a.store_id or os.environ.get("S3_BUCKET") or ""
    if not store_id:
        raise BackupError("invalid_destination", "Provide --store-id or S3_BUCKET when pruning.")
    ctx = PathContext.from_env(state_dir=a.state_dir or None, spike_dir=a.spike_dir or None, live_data_dir=a.live_data_dir or None)
    dest = validate_destination_path(a.dest, ctx)
    lock_path = _resolve_backup_lock_path(a.state_dir, a.lock_file)
    lock_cm = acquire_backup_lock(lock_path) if lock_path is not None else contextlib.nullcontext()
    with lock_cm:
        with PinnedDestination(dest) as pinned:
            kept, removed = prune_snapshots(
                dest,
                store_id,
                keep_daily=a.keep_daily,
                keep_weekly=a.keep_weekly,
                dry_run=bool(a.dry_run),
                pinned_dest=pinned,
            )
    emit("done", kept=kept, removed=removed, dry_run=bool(a.dry_run))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="Emit one compact JSON event per line on stdout.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("init", help="Validate and claim a backup folder by writing .pioneer-backup.json")
    i.add_argument("--dest", required=True)
    i.add_argument("--store-id", default="")
    i.add_argument("--source", default="")
    i.add_argument("--state-dir", default="")
    i.add_argument("--spike-dir", default="")
    i.add_argument("--live-data-dir", default="")

    c = sub.add_parser("create", help="Create a verified read-only snapshot")
    c.add_argument("--source", default="")
    c.add_argument("--store-id", default="")
    c.add_argument("--assets-bucket", default="")
    c.add_argument("--dest", required=True)
    c.add_argument(
        "--state-dir",
        default="",
        help="Datalake state directory; required when backing up a live store so waiting chats/attachments are archived and active saves coordinate via save.lock.",
    )
    c.add_argument("--spike-dir", default="")
    c.add_argument("--live-data-dir", default="")
    c.add_argument("--lock-file", default="")
    c.add_argument("--base-url", default="")
    c.add_argument("--date", default="")
    c.add_argument("--pin", default="")
    c.add_argument("--prune", action="store_true")
    c.add_argument("--keep-daily", type=int, default=7)
    c.add_argument("--keep-weekly", type=int, default=4)
    c.add_argument("--same-fs-min-free-gib", type=float, default=None)
    c.add_argument("--init", action="store_true", help="Claim an empty/new folder during create (default: require existing marker).")
    c.add_argument("--require-marker", action="store_true", help="Require existing matching .pioneer-backup.json marker (default behavior).")
    c.add_argument(
        "--allow-missing-previous-tables",
        action="store_true",
        help="Allow proceeding when a table present in the previous snapshot is intentionally no longer present.",
    )

    v = sub.add_parser("verify", help="Verify snapshot SHA256SUMS, assets-pool, and archives")
    v.add_argument("snapshot")
    v.add_argument("--assets-pool", default="")
    v.add_argument("--deep", action="store_true")

    r = sub.add_parser("restore", help="Verify and restore a snapshot into a fresh SeaweedFS bucket")
    r.add_argument("snapshot")
    r.add_argument("--target-bucket", required=True)
    r.add_argument("--target-assets-bucket", default="")
    r.add_argument("--assets-pool", default="")
    r.add_argument("--restore-state", default="")
    r.add_argument("--keep-restored-endpoints", action="store_true")

    l = sub.add_parser("list", help="List snapshots owned by this store")
    l.add_argument("--dest", required=True)
    l.add_argument("--store-id", default="")

    p = sub.add_parser("prune", help="Prune expired snapshots owned by this store")
    p.add_argument("--dest", required=True)
    p.add_argument("--store-id", default="")
    p.add_argument("--state-dir", default="")
    p.add_argument("--spike-dir", default="")
    p.add_argument("--live-data-dir", default="")
    p.add_argument("--lock-file", default="")
    p.add_argument("--keep-daily", type=int, default=7)
    p.add_argument("--keep-weekly", type=int, default=4)
    p.add_argument("--dry-run", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> None:
    global _JSON_MODE
    a = build_parser().parse_args(argv)
    _JSON_MODE = bool(a.json)
    try:
        {
            "init": cmd_init,
            "create": cmd_create,
            "verify": cmd_verify,
            "restore": cmd_restore,
            "list": cmd_list,
            "prune": cmd_prune,
        }[a.cmd](a)
    except BackupError as e:
        detail = sanitize_error_detail(e.detail) if e.detail else None
        if detail:
            emit("error", code=e.code, message=e.message, detail=detail)
            if _JSON_MODE:
                print(f"ERROR ({e.code}): {detail}", file=sys.stderr, flush=True)
        else:
            emit("error", code=e.code, message=e.message)
        raise SystemExit(e.exit_code)
    except Exception as e:
        detail = sanitize_error_detail(f"{type(e).__name__}: {e}")
        emit("error", code="backup_failed", message=ERROR_MESSAGES["backup_failed"], detail=detail)
        print(f"Detail: {detail}", file=sys.stderr, flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
