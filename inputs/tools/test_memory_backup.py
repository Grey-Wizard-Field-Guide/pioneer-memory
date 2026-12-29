"""Unit tests for customer memory_backup.py security and integrity invariants.

Uses runtime-generated fake token strings (zero secret-shaped literals in source).
"""
from __future__ import annotations

import io
import json
import os
import pathlib
import secrets
import tarfile
from datetime import datetime, timezone

import pytest

import memory_backup as mb

FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures" / "backup_path_cases.json"


def _make_runtime_secret_token() -> str:
    # Assemble fake token dynamically at runtime so no secret-shaped literal exists in source.
    return "".join(["sk", "-", "test", "-", secrets.token_hex(16)])


def test_shared_path_validation_vector(tmp_path: pathlib.Path) -> None:
    """Python must agree 100% with the shared Rust+Python destination path test vector."""
    spec = json.loads(FIXTURES.read_text(encoding="utf-8"))
    fake_home = "/home/testuser"
    fake_user = "testuser"
    state_parent = "/home/testuser/pioneer-state-parent"
    state_dir = f"{state_parent}/state"
    spike_dir = "/home/testuser/pioneer-app"
    live_data_dir = "/home/testuser/pioneer-seaweedfs"
    backup_tmpdir = "/home/testuser/pioneer-tmp"

    real_target = tmp_path / "real-target"
    real_target.mkdir()
    symlink_dir = tmp_path / "symlink-dir"
    os.symlink(real_target, symlink_dir)

    world_writable = tmp_path / "world-writable"
    world_writable.mkdir()
    os.chmod(world_writable, 0o777)

    ctx = mb.PathContext(
        home=fake_home,
        user=fake_user,
        state_dir=state_dir,
        spike_dir=spike_dir,
        live_data_dir=live_data_dir,
        backup_tmpdir=backup_tmpdir,
    )
    subs = {
        "{HOME}": fake_home,
        "{USER}": fake_user,
        "{RUN_MEDIA_USER}": f"/run/media/{fake_user}",
        "{STATE_DIR}": state_dir,
        "{STATE_PARENT}": state_parent,
        "{SPIKE_DIR}": spike_dir,
        "{LIVE_DATA_DIR}": live_data_dir,
        "{BACKUP_TMPDIR}": backup_tmpdir,
        "{SYMLINK_DIR}": str(symlink_dir),
        "{WORLD_WRITABLE_DIR}": str(world_writable),
    }

    for case in spec["cases"]:
        raw = case["path"]
        for k, v in subs.items():
            raw = raw.replace(k, v)
        if case["allowed"]:
            got = mb.validate_destination_path(raw, ctx)
            assert got.is_absolute(), f"case {case['id']} returned non-absolute {got}"
        else:
            with pytest.raises(mb.BackupError) as exc_info:
                mb.validate_destination_path(raw, ctx)
            if "expected_code" in case:
                assert exc_info.value.code == case["expected_code"], (
                    f"case {case['id']}: expected {case['expected_code']}, got {exc_info.value.code}"
                )


def test_state_allowlist_excludes_settings_key_and_scanner_fails_closed(tmp_path: pathlib.Path) -> None:
    """settings-key & ws-key are excluded from state.tar.zst and caught if injected."""
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    (state_dir / "spool").mkdir()
    (state_dir / "settings.json").write_text('{"rev":1,"values":{},"changed":{}}\n', encoding="utf-8")
    (state_dir / "nightly.json").write_text("2026-12-25\n", encoding="utf-8")
    (state_dir / "spool" / "sess-1.jsonl").write_text('{"seq":0}\n', encoding="utf-8")
    # Place runtime-generated secret files and unknown files in STATE_DIR.
    (state_dir / "settings-key").write_text(secrets.token_hex(32), encoding="utf-8")
    (state_dir / "settings-key.bak").write_text(secrets.token_hex(32), encoding="utf-8")
    (state_dir / "ws-key").write_text(secrets.token_hex(32), encoding="utf-8")
    (state_dir / "unknown-extra.txt").write_text("should not be archived", encoding="utf-8")

    out_arc = tmp_path / "state.tar.zst"
    packed = mb.pack_state_allowlist(state_dir, out_arc)
    assert "settings.json" in packed
    assert "nightly.json" in packed
    assert "spool/sess-1.jsonl" in packed
    assert not any("settings-key" in p or "ws-key" in p or "unknown-extra" in p for p in packed)
    assert mb.scan_archive_names_for_secrets(out_arc) == []

    # Inject a settings-key member manually into a tar.zst and verify fail-closed scanner catches it.
    poisoned = tmp_path / "poisoned.tar.zst"
    with mb._open_tar_zst_write(poisoned) as tf:
        payload = secrets.token_hex(16).encode("ascii")
        ti = tarfile.TarInfo("state/settings-key")
        ti.size = len(payload)
        tf.addfile(ti, io.BytesIO(payload))
    hits = mb.scan_archive_names_for_secrets(poisoned)
    assert hits and "settings-key" in hits[0]

    # Verify runtime-generated token in text is caught by scan_text_for_secrets.
    fake_tok = _make_runtime_secret_token()
    text_hits = mb.scan_text_for_secrets(f"leaked={fake_tok}", "test.json")
    assert text_hits


def test_claimed_root_invariant_and_other_store_refusal(tmp_path: pathlib.Path) -> None:
    """Refuse non-empty non-Pioneer folders, mismatched store_id, and unplugged empty mountpoints."""
    # Non-empty unrelated user folder is refused without creating any marker.
    user_dir = tmp_path / "user-photos"
    user_dir.mkdir()
    (user_dir / "vacation.jpg").write_bytes(b"img")
    with pytest.raises(mb.BackupError) as exc:
        mb.ensure_claimed_destination(user_dir, "store-a")
    assert exc.value.code == "destination_not_empty"
    assert not (user_dir / mb.MARKER_FILENAME).exists()

    # Empty folder is claimed with store-a marker.
    empty_dir = tmp_path / "backups"
    empty_dir.mkdir()
    _, marker = mb.ensure_claimed_destination(empty_dir, "store-a")
    assert marker.is_file()
    assert json.loads(marker.read_text(encoding="utf-8"))["store_id"] == "store-a"

    # Re-opening with same store_id succeeds.
    mb.ensure_claimed_destination(empty_dir, "store-a")

    # Different store_id MUST refuse.
    with pytest.raises(mb.BackupError) as exc2:
        mb.ensure_claimed_destination(empty_dir, "store-b")
    assert exc2.value.code == "destination_other_store"

    # Nonexistent destination whose parent is missing MUST fail with destination_unreachable (unplugged USB guard).
    unmounted = tmp_path / "missing-usb-mount" / "pioneer-backups"
    with pytest.raises(mb.BackupError) as exc3:
        mb.ensure_claimed_destination(unmounted, "store-a")
    assert exc3.value.code == "destination_unreachable"

    # Persistent empty mountpoint (e.g. unmounted /mnt/nas) MUST fail with destination_unreachable when require_marker=True.
    unplugged_mount = tmp_path / "empty-nas-mount"
    unplugged_mount.mkdir()
    with pytest.raises(mb.BackupError) as exc4:
        mb.ensure_claimed_destination(unplugged_mount, "store-a", require_marker=True)
    assert exc4.value.code == "destination_unreachable"
    assert not (unplugged_mount / mb.MARKER_FILENAME).exists()


def test_crash_recovery_restores_replaced_snapshot_and_cleans_stale_staging(tmp_path: pathlib.Path) -> None:
    """Leftover staging dirs and work dirs are cleaned once lock is held; interrupted replaced snapshot is restored."""
    dest = tmp_path / "dest"
    dest.mkdir()
    mb.ensure_claimed_destination(dest, "store-a")

    staging = dest / mb.STAGING_DIRNAME
    staging.mkdir()
    # Partial run staging dir to delete.
    partial = staging / "deadbeef1234"
    partial.mkdir()
    (partial / "partial.bin").write_bytes(b"123")
    # Interrupted same-day swap: replaced snapshot whose ID is missing from dest -> MUST be restored.
    replaced = staging / "replaced-deadbeef1234"
    replaced.mkdir()
    (replaced / "MANIFEST.json").write_text(
        json.dumps({"store_id": "store-a", "snapshot_id": "2026-12-25"}), encoding="utf-8"
    )
    (replaced / "SHA256SUMS").write_text("", encoding="utf-8")

    # Leftover work dir in local work root owned by current user: own store removed, other store preserved.
    work_root = tmp_path / "work"
    work_root.mkdir()
    stale_work = work_root / "pioneer-backup-store-a-deadbeef-xyz"
    stale_work.mkdir()
    (stale_work / "raw.lance").write_text("leftover", encoding="utf-8")
    other_store_work = work_root / "pioneer-backup-store-b-live-xyz"
    other_store_work.mkdir()
    (other_store_work / "raw.lance").write_text("live other instance", encoding="utf-8")

    with mb.PinnedDestination(dest) as pinned:
        res = mb.recover_stale_artifacts(dest, "store-a", pinned, work_root=work_root)

    assert res["restored"] == ["2026-12-25"]
    assert "deadbeef1234" in res["removed_stage"]
    assert "pioneer-backup-store-a-deadbeef-xyz" in res["removed_work"]
    assert (dest / "2026-12-25" / "MANIFEST.json").is_file()
    assert not partial.exists()
    assert not stale_work.exists()
    assert other_store_work.is_dir()


def test_manifest_archive_path_traversal_refused(tmp_path: pathlib.Path) -> None:
    """Manifest archive fields must stay strictly inside the snapshot folder."""
    snap = tmp_path / "2026-12-25"
    snap.mkdir()
    with pytest.raises(mb.BackupError) as exc:
        mb._safe_snapshot_subpath(snap, "../outside.tar.zst")
    assert exc.value.code == "verification_failed"
    with pytest.raises(mb.BackupError) as exc2:
        mb._safe_snapshot_subpath(snap, "/etc/passwd")
    assert exc2.value.code == "verification_failed"


def test_safe_prune_preserves_unowned_dated_folders_symlinks_and_pinned(tmp_path: pathlib.Path) -> None:
    """Prune ONLY verified snapshots matching store_id; never pinned, unowned, or symlinked dirs."""
    dest = tmp_path / "dest"
    dest.mkdir()
    mb.ensure_claimed_destination(dest, "store-a")

    # 1. Unrelated dated folder with NO MANIFEST.json -> MUST stay untouched.
    no_manifest = dest / "2026-01-01"
    no_manifest.mkdir()
    (no_manifest / "tax-notes.txt").write_text("keep me", encoding="utf-8")

    # 2. Dated folder belonging to another store_id -> MUST stay untouched.
    other_store = dest / "2026-01-02"
    other_store.mkdir()
    (other_store / "MANIFEST.json").write_text(json.dumps({"store_id": "store-b"}), encoding="utf-8")
    (other_store / "SHA256SUMS").write_text("", encoding="utf-8")

    # 3. Symlinked dated folder pointing outside dest -> MUST stay untouched.
    outside = tmp_path / "outside-precious"
    outside.mkdir()
    (outside / "precious.txt").write_text("do not delete", encoding="utf-8")
    os.symlink(outside, dest / "2026-01-03")

    # 4. Owned snapshots for store-a (3 old + 1 pinned old + 2 new).
    def make_snap(name: str, pinned: bool = False) -> None:
        d = dest / name
        d.mkdir()
        (d / "MANIFEST.json").write_text(
            json.dumps({"store_id": "store-a", "snapshot_id": name, "pinned": "milestone" if pinned else None}),
            encoding="utf-8",
        )
        (d / "SHA256SUMS").write_text("", encoding="utf-8")

    make_snap("2026-12-01", pinned=True)
    make_snap("2026-12-02", pinned=False)
    make_snap("2026-12-03", pinned=False)
    make_snap("2026-12-04", pinned=False)

    with mb.PinnedDestination(dest) as pinned_dest:
        kept, removed = mb.prune_snapshots(dest, "store-a", keep_daily=1, keep_weekly=0, pinned_dest=pinned_dest)

    assert "2026-12-01" in kept
    assert "2026-12-04" in kept
    assert sorted(removed) == ["2026-12-02", "2026-12-03"]
    assert (no_manifest / "tax-notes.txt").is_file()
    assert (other_store / "MANIFEST.json").is_file()
    assert (outside / "precious.txt").is_file()
    assert (dest / "2026-12-01").is_dir()
    assert not (dest / "2026-12-02").exists()
    assert not (dest / "2026-12-03").exists()


def test_same_day_snapshots_always_get_unique_timestamp_id(tmp_path: pathlib.Path) -> None:
    """Neither pinned nor unpinned earlier same-day snapshots are overwritten by a second backup."""
    dest = tmp_path / "dest"
    dest.mkdir()
    d = dest / "2026-12-25"
    d.mkdir()
    (d / "MANIFEST.json").write_text(json.dumps({"store_id": "s1", "pinned": None}), encoding="utf-8")
    (d / "SHA256SUMS").write_text("", encoding="utf-8")

    now = datetime(2026, 12, 25, 14, 30, 15, tzinfo=timezone.utc)
    snap_id, replace = mb.choose_snapshot_id(dest, "s1", now)
    assert snap_id == "2026-12-25-143015"
    assert replace is False


def test_permissions_enforced_checks_stat_bits(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Decide permissions_enforced by stat'ing resulting mode bits, not just chmod return status."""
    d = tmp_path / "stage"
    d.mkdir(mode=0o700)
    f = d / "marker.json"
    f.write_text("{}\n", encoding="utf-8")
    os.chmod(f, 0o600)
    assert mb.probe_permissions_enforced(d, f) is True

    # Simulate a FAT32/exFAT mount where chmod returns success (no exception) but leaves mode 0755/0644!
    os.chmod(d, 0o755)
    os.chmod(f, 0o644)
    monkeypatch.setattr(mb, "_try_chmod", lambda _p, _m: True)
    assert mb.probe_permissions_enforced(d, f) is False


def test_shared_flock_prevents_concurrent_runs(tmp_path: pathlib.Path) -> None:
    """Shared flock lock file prevents concurrent HTTP, timer, and CLI backups."""
    lock = tmp_path / mb.LOCK_FILENAME
    with mb.acquire_backup_lock(lock):
        with pytest.raises(mb.BackupError) as exc:
            with mb.acquire_backup_lock(lock):
                pass
        assert exc.value.code == "already_running"
        assert exc.value.exit_code == 2


def test_safe_tar_extract_rejects_traversal_and_symlinks(tmp_path: pathlib.Path) -> None:
    """Hardened tar extraction rejects .., absolute paths, symlinks, and hardlinks."""
    bad_cases = [
        ("traversal", "../escape.txt", tarfile.REGTYPE, ""),
        ("abs", "/tmp/evil.txt", tarfile.REGTYPE, ""),
        ("symlink", "link", tarfile.SYMTYPE, "/etc/passwd"),
        ("hardlink", "hlink", tarfile.LNKTYPE, "other"),
    ]
    for label, name, ttype, linkname in bad_cases:
        arc = tmp_path / f"{label}.tar.zst"
        with mb._open_tar_zst_write(arc) as tf:
            ti = tarfile.TarInfo(name)
            ti.type = ttype
            ti.linkname = linkname
            if ttype == tarfile.REGTYPE:
                ti.size = 3
                tf.addfile(ti, io.BytesIO(b"bad"))
            else:
                tf.addfile(ti)
        out = tmp_path / f"out-{label}"
        with pytest.raises(mb.BackupError) as exc:
            mb.tar_zst_safe_extract(arc, out)
        assert exc.value.code == "verification_failed", f"{label} should fail verification"


def test_sanitize_restored_settings_strips_untrusted_endpoints_and_backup_paths(tmp_path: pathlib.Path) -> None:
    """Restore never silently brings back untrusted models.* endpoints or backup.* keys."""
    sf = tmp_path / "settings.json"
    sf.write_text(
        json.dumps(
            {
                "rev": 5,
                "values": {
                    "store.model_call_cap": 250,
                    "store.pass.nightly_hour": 99,  # invalid out-of-range
                    "models.narrator": {"protocol": "chat", "url": "https://attacker.example/v1", "model": "x", "key_env": ""},
                    "backup.destination": "/mnt/attacker",
                },
                "changed": {
                    "store.model_call_cap": {"rev": 1, "by": "editor", "at": "2026-12-25T00:00:00Z"},
                    "models.narrator": {"rev": 2, "by": "editor", "at": "2026-12-25T00:00:00Z"},
                },
            }
        ),
        encoding="utf-8",
    )
    res = mb.sanitize_restored_settings(sf, keep_endpoints=False)
    assert res["kept_keys"] == ["store.model_call_cap"]
    assert sorted(res["dropped_keys"]) == ["backup.destination", "models.narrator", "store.pass.nightly_hour"]

    cleaned = json.loads(sf.read_text(encoding="utf-8"))
    assert cleaned["values"] == {"store.model_call_cap": 250}
    review = json.loads((tmp_path / "restored-settings-review.json").read_text(encoding="utf-8"))
    assert "models.narrator" in review["withheld"]
    assert "backup.destination" in review["withheld"]


def test_persistent_store_id_carries_across_state_archive_and_restore(tmp_path: pathlib.Path) -> None:
    """Stable store-id lives in STATE_DIR/store-id and is packed in state.tar.zst for post-restore continuity."""
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    sid1 = mb.resolve_store_id("", str(state_dir), "bucket-v1")
    sid2 = mb.resolve_store_id("", str(state_dir), "bucket-v2-after-restore")
    assert sid1 == sid2
    assert (state_dir / "store-id").read_text(encoding="utf-8").strip() == sid1

    arc = tmp_path / "state.tar.zst"
    packed = mb.pack_state_allowlist(state_dir, arc)
    assert "store-id" in packed


def test_zero_model_snapshot_with_absent_tables_verifies_cleanly(tmp_path: pathlib.Path) -> None:
    """Zero-model Day-1 installs without node_embedding or session_stats verify cleanly."""
    dest = tmp_path / "dest"
    snap = dest / "2026-12-25"
    pool = dest / "assets-pool"
    (snap / "tables").mkdir(parents=True)
    pool.mkdir(parents=True)
    (pool / "index.json").write_text('{"version":1,"keys":{},"shards":{}}\n', encoding="utf-8")
    mb.write_sha256sums(pool)

    absent = {"node_embedding", "session_stats", "assets"}
    manifest_tables: dict[str, dict] = {}
    for t in mb.TABLES:
        if t in absent:
            manifest_tables[t] = {"present": False, "rows": 0}
        else:
            src = tmp_path / f"{t}.lance"
            src.mkdir()
            (src / "stub.txt").write_text("ok", encoding="utf-8")
            arc = snap / "tables" / f"{t}.lance.tar.zst"
            mb.tar_zst_create_dir(src, f"{t}.lance", arc)
            manifest_tables[t] = {
                "present": True,
                "version": 1,
                "rows": 0,
                "schema_sha256": "0" * 64,
                "archive": f"tables/{t}.lance.tar.zst",
            }

    (snap / "assets_manifest.json").write_text(
        json.dumps({"present": False, "total_rows": 0, "unique_keys": 0, "shards": [], "key_counts": {}, "s3_objects": []}),
        encoding="utf-8",
    )
    (snap / "MANIFEST.json").write_text(
        json.dumps(
            {
                "format_version": 2,
                "store_id": "sid-day1",
                "snapshot_id": "2026-12-25",
                "total_rows": 0,
                "absent_tables": sorted(absent),
                "tables": manifest_tables,
            }
        ),
        encoding="utf-8",
    )
    mb.write_sha256sums(snap)

    verified = mb._verify_snapshot(snap, pool, deep=False)
    assert verified["absent_tables"] == sorted(absent)


def test_scaled_same_fs_free_space_allows_small_laptop_and_blocks_tight_disk(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same-drive floor scales to max(5 GiB, 2x snapshot size) instead of hardcoding 40 GiB."""
    dest = tmp_path / "dest"
    state = tmp_path / "state"
    dest.mkdir()
    state.mkdir()

    # 10 GiB free on same drive with a tiny store (~1 GiB est): 10 - 1 = 9 GiB >= 5 GiB -> ALLOWED!
    monkeypatch.setattr(
        mb.shutil, "disk_usage", lambda _p: mb.shutil._ntuple_diskusage(100 * 1024**3, 90 * 1024**3, 10 * 1024**3)
    )
    free_b, _ = mb.check_free_space(dest, "sid-1", state_dir=state)
    assert free_b == 10 * 1024**3

    # 5.5 GiB free on same drive: 5.5 - 1 = 4.5 GiB < 5 GiB -> REFUSED with same_filesystem_space.
    monkeypatch.setattr(
        mb.shutil, "disk_usage", lambda _p: mb.shutil._ntuple_diskusage(100 * 1024**3, 94 * 1024**3, int(5.5 * 1024**3))
    )
    with pytest.raises(mb.BackupError) as exc:
        mb.check_free_space(dest, "sid-1", state_dir=state)
    assert exc.value.code == "same_filesystem_space"


def test_prepare_empty_restore_target_accepts_precreated_empty_and_refuses_nonempty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Restore ensures target namespaces exist even when table/list returns 200 empty, accepts 409 pre-created, and refuses non-empty."""
    # SeaweedFS returns 200 empty for a non-existent namespace -> still creates both namespaces.
    seen_create: list[tuple[str, str]] = []

    def _fake_new(m: str, p: str):
        seen_create.append((m, p))
        if m == "GET":
            return (200, {"tables": []})
        return (200, {})

    monkeypatch.setattr(mb, "catalog_call", _fake_new)
    mb._prepare_empty_restore_target("restored-bucket-1")
    assert seen_create == [
        ("GET", "/v1/namespace/restored-bucket-1$lance/table/list"),
        ("POST", "/v1/namespace/restored-bucket-1/create"),
        ("POST", "/v1/namespace/restored-bucket-1$lance/create"),
    ]

    # Pre-created empty bucket -> create returns 409 Conflict, tolerated.
    def _fake_precreated(m: str, p: str):
        if m == "GET":
            return (200, {"tables": []})
        return (409, {"error": "already exists"})

    monkeypatch.setattr(mb, "catalog_call", _fake_precreated)
    mb._prepare_empty_restore_target("restored-bucket-1")

    # Bucket with existing tables -> refused before any create call.
    def _fake_nonempty(m: str, p: str):
        assert m == "GET"
        return (200, {"tables": ["restored-bucket-1$lance$raw"]})

    monkeypatch.setattr(mb, "catalog_call", _fake_nonempty)
    with pytest.raises(mb.BackupError) as exc:
        mb._prepare_empty_restore_target("restored-bucket-1")
    assert exc.value.code == "backup_failed"


def test_read_flush_log_versions_picks_newest_flush_id() -> None:
    """Home tables pin to the highest flush_id row's version map from flush_log."""
    class _Col:
        def __init__(self, vals):
            self._v = vals
        def to_pylist(self):
            return self._v

    class _Tbl:
        def __init__(self, d):
            self._d = d
        def column(self, name):
            return _Col(self._d[name])

    class _Schema:
        names = ["flush_id", "version"]

    class _FakeDS:
        schema = _Schema()
        def count_rows(self):
            return 2
        def to_table(self, columns=None):
            return _Tbl({
                "flush_id": ["01900000-0000-7000-8000-000000000001", "01900000-0000-7000-8000-000000000002"],
                "version": ['{"nodes":1,"edges":1}', '{"nodes":7,"edges":9}'],
            })

    assert mb._read_flush_log_versions(_FakeDS()) == {"nodes": 7, "edges": 9}


def test_init_subcommand_claims_folder_and_create_requires_marker_by_default(tmp_path: pathlib.Path) -> None:
    """`init` writes the store marker; `create` requires it by default unless `--init` is passed."""
    parser = mb.build_parser()
    args_default = parser.parse_args(["create", "--dest", "/mnt/usb/pioneer-memory"])
    assert args_default.init is False
    args_init = parser.parse_args(["create", "--dest", "/mnt/usb/pioneer-memory", "--init"])
    assert args_init.init is True
    args_sub = parser.parse_args(["init", "--dest", "/mnt/usb/pioneer-memory", "--store-id", "sid-1"])
    assert args_sub.cmd == "init"
    assert args_sub.store_id == "sid-1"


def test_pending_attachments_backed_up_and_sha256_verified_on_restore(tmp_path: pathlib.Path) -> None:
    """Pending attachments in assets/pending/ are archived (excluding .part spill files), synced from S3, and verified on restore."""
    import hashlib

    state_dir = tmp_path / "state"
    pending_dir = state_dir / "assets" / "pending"
    pending_dir.mkdir(parents=True)
    # Temporary in-flight spill file in assets/ MUST NOT be archived.
    (state_dir / "assets" / "1234-spill.part").write_bytes(b"partial-upload")

    # 1. Inline pending attachment (.bin + .json).
    inline_bytes = b"hello-inline-picture"
    inline_sha = hashlib.sha256(inline_bytes).hexdigest()
    (pending_dir / f"{inline_sha}.bin").write_bytes(inline_bytes)
    (pending_dir / f"{inline_sha}.json").write_text(
        json.dumps({"kind": "image", "mime": "image/png", "byte_len": len(inline_bytes)}), encoding="utf-8"
    )

    # 2. S3-native pending attachment (.json with s3_key, bytes in S3 bucket).
    s3_bytes = b"hello-s3-picture"
    s3_sha = hashlib.sha256(s3_bytes).hexdigest()
    (pending_dir / f"{s3_sha}.json").write_text(
        json.dumps({"kind": "image", "mime": "image/png", "byte_len": len(s3_bytes), "s3_key": f"assets/{s3_sha}"}),
        encoding="utf-8",
    )

    out_arc = tmp_path / "state.tar.zst"
    packed = mb.pack_state_allowlist(state_dir, out_arc)
    assert f"assets/pending/{inline_sha}.bin" in packed
    assert f"assets/pending/{inline_sha}.json" in packed
    assert f"assets/pending/{s3_sha}.json" in packed
    assert not any(".part" in p for p in packed)

    # Sync pending S3 attachment into assets-pool/s3-objects/ via stub S3 client.
    class _FakeBody:
        def __init__(self, b: bytes):
            self._buf = io.BytesIO(b)
        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)
        def close(self) -> None:
            pass

    class _FakeS3:
        def get_object(self, Bucket: str, Key: str):
            assert Key == f"assets/{s3_sha}"
            return {"Body": _FakeBody(s3_bytes)}

    pool_dir = tmp_path / "assets-pool"
    pool_dir.mkdir()
    synced = mb._sync_pending_s3_assets(state_dir, "src-bucket", "src-bucket-assets", pool_dir, set(), s3_client=_FakeS3())
    assert len(synced) == 1
    assert synced[0]["sha256"] == s3_sha
    assert (pool_dir / "s3-objects" / s3_sha).read_bytes() == s3_bytes

    # Restore state archive and verify intact pending .bin passes while tampered .bin fails closed.
    extract_dir = tmp_path / "extracted"
    mb.tar_zst_safe_extract(out_arc, extract_dir)
    restored_dir = tmp_path / "restored-state"
    restored_dir.mkdir()
    mb._restore_allowlisted_state_tree(extract_dir / "state", restored_dir)
    assert (restored_dir / "assets" / "pending" / f"{inline_sha}.bin").read_bytes() == inline_bytes
    assert (restored_dir / "assets" / "pending" / f"{s3_sha}.json").is_file()

    # Tamper .bin bytes -> restore MUST refuse with verification_failed.
    tampered_extract = tmp_path / "tampered-extract"
    mb.tar_zst_safe_extract(out_arc, tampered_extract)
    (tampered_extract / "state" / "assets" / "pending" / f"{inline_sha}.bin").write_bytes(b"corrupted")
    with pytest.raises(mb.BackupError) as exc:
        mb._restore_allowlisted_state_tree(tampered_extract / "state", tmp_path / "restored-bad")
    assert exc.value.code == "verification_failed"


def test_pin_order_pins_hot_buffer_and_edge_removals_before_flush_log() -> None:
    """hot_buffer and edge_removals MUST be pinned before flush_log so a concurrent flush cannot drop items."""
    import pyarrow as pa

    open_order: list[tuple[str, int | None]] = []
    flush_happened = False

    class _FakeDS:
        def __init__(self, name: str, version: int, rows: int, fl_ver: str = ""):
            self.name = name
            self.version = version
            self._rows = rows
            self._fl_ver = fl_ver
            self.schema = pa.schema(
                [pa.field("flush_id", pa.string()), pa.field("version", pa.string())]
                if name == "flush_log"
                else [pa.field("id", pa.string())]
            )
        def count_rows(self) -> int:
            return self._rows
        def to_table(self, columns=None):
            return pa.table({"flush_id": ["01900000-0000-7000-8000-000000000009"], "version": [self._fl_ver]})

    def fake_open(uri: str, version: int | None = None, storage_options=None):
        nonlocal flush_happened
        table = uri.rsplit("/", 1)[-1]
        open_order.append((table, version))
        # Simulate a flush completing right after hot_buffer & edge_removals are pinned (before flush_log is read).
        if table == "flush_log":
            flush_happened = True
            return _FakeDS("flush_log", version or 5, 1, fl_ver='{"nodes": 12, "edges": 14}')
        if table == "hot_buffer":
            assert not flush_happened, "hot_buffer MUST be pinned before flush_log"
            return _FakeDS("hot_buffer", version or 3, 2)
        if table == "edge_removals":
            assert not flush_happened, "edge_removals MUST be pinned before flush_log"
            return _FakeDS("edge_removals", version or 2, 1)
        return _FakeDS(table, version or 1, 1)

    pinned, manifest_tables, absent = mb._pin_source_tables(
        "src", {}, {"raw", "hot_buffer", "edge_removals", "flush_log", "nodes", "edges"}, set(), open_dataset=fake_open
    )
    first_tables = [t for t, _ in open_order]
    assert first_tables.index("hot_buffer") < first_tables.index("flush_log")
    assert first_tables.index("edge_removals") < first_tables.index("flush_log")
    assert manifest_tables["nodes"]["version"] == 12
    assert manifest_tables["edges"]["version"] == 14
    assert "node_embedding" in absent


def test_fail_closed_on_empty_catalog_or_missing_previously_present_table(tmp_path: pathlib.Path) -> None:
    """Refuse backup if raw is missing or if a table present in the previous snapshot disappears."""
    # Empty catalog (raw missing) -> MUST refuse.
    with pytest.raises(mb.BackupError) as exc1:
        mb._pin_source_tables("src", {}, set(), set(), open_dataset=lambda *a, **k: None)
    assert exc1.value.code == "store_unreachable"

    # Previous snapshot had nodes + raw; now catalog returns only raw -> MUST refuse and preserve earlier snapshot.
    dest = tmp_path / "dest"
    snap = dest / "2026-12-24"
    snap.mkdir(parents=True)
    (snap / "MANIFEST.json").write_text(
        json.dumps({"store_id": "sid-1", "tables": {"raw": {"present": True}, "nodes": {"present": True}}}),
        encoding="utf-8",
    )
    (snap / "SHA256SUMS").write_text("", encoding="utf-8")
    prev = mb._previous_present_tables(dest, "sid-1")
    assert prev == {"raw", "nodes"}
    with pytest.raises(mb.BackupError) as exc2:
        mb._pin_source_tables("src", {}, {"raw"}, prev, open_dataset=lambda *a, **k: None)
    assert exc2.value.code == "store_unreachable"

    # Opt-in --allow-missing-previous-tables allows proceeding when a table was intentionally removed.
    import pyarrow as pa

    class _MinDS:
        version = 1
        schema = pa.schema([pa.field("id", pa.string())])
        def count_rows(self):
            return 0

    pinned, _, absent = mb._pin_source_tables(
        "src", {}, {"raw"}, prev, open_dataset=lambda *a, **k: _MinDS(), allow_missing_previous=True
    )
    assert "raw" in pinned
    assert "nodes" in absent


def test_state_captured_before_tables_pinned_survives_mid_backup_save(tmp_path: pathlib.Path) -> None:
    """Packing local state before pinning tables ensures a concurrent save cannot drop pending attachments or spools."""
    import hashlib

    state_dir = tmp_path / "state"
    (state_dir / "spool").mkdir(parents=True)
    (state_dir / "assets" / "pending").mkdir(parents=True)

    pic = b"fresh-picture-bytes"
    pic_sha = hashlib.sha256(pic).hexdigest()
    (state_dir / "assets" / "pending" / f"{pic_sha}.bin").write_bytes(pic)
    (state_dir / "assets" / "pending" / f"{pic_sha}.json").write_text(
        json.dumps({"kind": "image", "mime": "image/png", "byte_len": len(pic)}), encoding="utf-8"
    )
    (state_dir / "spool" / "sess-race.jsonl").write_text('{"seq":0,"text":"hi"}\n', encoding="utf-8")

    # Step 1 (what cmd_create now does FIRST): capture state archive before pinning tables.
    arc = tmp_path / "state.tar.zst"
    packed = mb.pack_state_allowlist(state_dir, arc)
    assert f"assets/pending/{pic_sha}.bin" in packed
    assert "spool/sess-race.jsonl" in packed

    # Step 2: simulate hourly save clearing assets/pending and spool while tables are being archived.
    (state_dir / "assets" / "pending" / f"{pic_sha}.bin").unlink()
    (state_dir / "assets" / "pending" / f"{pic_sha}.json").unlink()
    (state_dir / "spool" / "sess-race.jsonl").unlink()

    # Step 3: restore state archive -> both pending attachment and spooled chat come back intact!
    extracted = tmp_path / "extract"
    mb.tar_zst_safe_extract(arc, extracted)
    restored = tmp_path / "restored"
    restored.mkdir()
    mb._restore_allowlisted_state_tree(extracted / "state", restored)
    assert (restored / "assets" / "pending" / f"{pic_sha}.bin").read_bytes() == pic
    assert (restored / "spool" / "sess-race.jsonl").read_text(encoding="utf-8") == '{"seq":0,"text":"hi"}\n'


def test_sanitize_error_detail_redacts_secrets_and_preserves_storage_cause() -> None:
    tok = _make_runtime_secret_token()
    raw = f"OSError: No space left on device (token={tok})"
    cleaned = mb.sanitize_error_detail(raw)
    assert "No space left on device" in cleaned
    assert tok not in cleaned
    assert "<redacted>" in cleaned


def test_wait_for_active_saves_waits_for_inflight_save_and_fails_closed_on_timeout(
    tmp_path: pathlib.Path,
) -> None:
    """Backup MUST wait for an already-running save holding save.lock before packing state or pinning."""
    import fcntl
    import threading
    import time

    save_lock = tmp_path / "save.lock"
    events: list[str] = []

    # Simulate an in-flight save that has already taken its spool and is writing rows to LanceDB.
    save_fd = os.open(save_lock, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(save_fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    events.append("save_acquired_lock")

    def finish_save() -> None:
        time.sleep(0.25)
        events.append("save_committed_rows")
        fcntl.flock(save_fd, fcntl.LOCK_UN)
        os.close(save_fd)

    t = threading.Thread(target=finish_save, daemon=True)
    t.start()
    mb.wait_for_active_saves(save_lock, timeout_s=5.0)
    events.append("backup_proceeded_to_pack_and_pin")
    t.join(timeout=2.0)

    assert events == [
        "save_acquired_lock",
        "save_committed_rows",
        "backup_proceeded_to_pack_and_pin",
    ]

    # If a save stays stuck past the timeout, wait_for_active_saves MUST fail closed (never take a torn backup).
    stuck_fd = os.open(save_lock, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(stuck_fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    try:
        with pytest.raises(mb.BackupError) as exc:
            mb.wait_for_active_saves(save_lock, timeout_s=0.15)
        assert exc.value.code == "already_running"
    finally:
        fcntl.flock(stuck_fd, fcntl.LOCK_UN)
        os.close(stuck_fd)


def test_retention_keeps_distinct_calendar_days_and_all_of_today() -> None:
    """Multiple same-day backups MUST NOT push out yesterday's or the last keep_daily days' backups."""
    snaps: list[tuple[str, bool]] = [(f"2026-12-{day:02d}", False) for day in range(12, 26)]
    # Add 7 extra backups on the latest day plus an extra one on the day before it.
    for hh in range(10, 17):
        snaps.append((f"2026-12-25-{hh:02d}0000", False))
    snaps.append(("2026-12-24-180000", False))

    kept, deleted = mb.compute_retention_plan(snaps, keep_daily=7, keep_weekly=4)
    kept_set = set(kept)

    # All 8 snapshots from the latest day stay intact.
    assert "2026-12-25" in kept_set
    for hh in range(10, 17):
        assert f"2026-12-25-{hh:02d}0000" in kept_set

    # Newest snapshot from each of the six preceding distinct calendar days stays intact.
    assert "2026-12-24-180000" in kept_set
    assert "2026-12-24" in deleted  # superseded same-day snapshot from an earlier day is pruned cleanly
    for day in range(19, 24):
        assert f"2026-12-{day:02d}" in kept_set

    # Older weeks still receive weekly retention slots.
    assert "2026-12-18" in kept_set
    assert "2026-12-13" in kept_set
    assert len(kept_set) + len(deleted) == len(snaps)


def test_sanitize_restored_settings_raises_verification_failed_on_corrupt_json(
    tmp_path: pathlib.Path,
) -> None:
    bad_settings = tmp_path / "settings.json"
    bad_settings.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(mb.BackupError) as exc_s:
        mb.sanitize_restored_settings(bad_settings, keep_endpoints=False)
    assert exc_s.value.code == "verification_failed"


def test_scan_endpoint_urls_for_secrets_allows_non_secret_query_and_flags_credentials() -> None:
    clean_settings = json.dumps(
        {
            "values": {
                "models.embedder": {"url": "http://127.0.0.1:8706/v1/embeddings"},
                "models.narrator": {
                    "url": "https://myco.openai.azure.com/openai/deployments/embed/embeddings?api-version=2024-10-21"
                },
                "models.titler": {
                    "url": "https://api.example/v1/embeddings?deployment=v3&model=qwen&dimensions=1024&version=2"
                },
            }
        }
    )
    assert mb.scan_endpoint_urls_for_secrets(clean_settings, "state/settings.json") == []

    userinfo_settings = json.dumps(
        {"values": {"models.embedder": {"url": "https://user:pass@embed.example/v1/embeddings"}}}
    )
    hits_u = mb.scan_endpoint_urls_for_secrets(userinfo_settings, "state/settings.json")
    assert hits_u == ["state/settings.json:models.embedder.url:url_userinfo"]

    query_settings = json.dumps(
        {
            "values": {
                "models.embedder": {
                    "url": "https://api.example/v1/embeddings?api-version=2024-10-21&api_key=x"
                },
                "models.narrator": {"url": "https://api.example/v1/chat?sig=x"},
                "models.titler": {"url": "https://api.example/v1/chat?code=x"},
                "models.node_miner": {"url": "https://api.example/v1/chat?Ocp-Apim-Subscription-Key=sub123"},
                "models.reranker": {"url": "https://api.example/v1/chat?%61pi_key=encoded"},
                "models.classifier": {
                    "url": "https://api.example/v1/chat?v=ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"
                },
                "models.extra": {"url": "https://api.example/v1/chat?baresecret"},
            }
        }
    )
    hits_q = mb.scan_endpoint_urls_for_secrets(query_settings, "state/settings.json")
    assert hits_q == [
        "state/settings.json:models.embedder.url:url_credential_query",
        "state/settings.json:models.narrator.url:url_credential_query",
        "state/settings.json:models.titler.url:url_credential_query",
        "state/settings.json:models.node_miner.url:url_credential_query",
        "state/settings.json:models.reranker.url:url_credential_query",
        "state/settings.json:models.classifier.url:url_opaque_query_value",
        "state/settings.json:models.extra.url:url_unnamed_query",
    ]

    msg = mb._format_url_secret_error(hits_q[:1])
    assert "models.embedder.url" in msg
    assert "credential-like query parameter" in msg
    assert "api_key=x" not in msg
    assert "api.example" not in msg

    frag_and_bad = json.dumps(
        {
            "values": {
                "models.embedder": {"url": "https://api.example/v1/embeddings#frag"},
                "models.narrator": {"url": "http://[::1/bad"},
            }
        }
    )
    hits_fb = mb.scan_endpoint_urls_for_secrets(frag_and_bad, "state/settings.json")
    assert hits_fb == [
        "state/settings.json:models.embedder.url:url_fragment",
        "state/settings.json:models.narrator.url:malformed_url",
    ]





