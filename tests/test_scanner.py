"""Tests for hf-cache-pruner scanner."""

import os
import time
from pathlib import Path

import pytest

from hf_cache_pruner import CacheEntry, CacheStats, default_cache_dir, scan_cache


def _make_model_dir(hub: Path, name: str, size: int = 1000) -> Path:
    d = hub / f"models--{name.replace('/', '--')}"
    d.mkdir(parents=True)
    (d / "model.safetensors").write_bytes(b"x" * size)
    (d / "config.json").write_text("{}")
    return d


class TestScanCache:
    def test_empty_cache(self, tmp_path):
        stats = scan_cache(tmp_path / "nonexistent")
        assert stats.total_models == 0
        assert stats.total_size_bytes == 0

    def test_scan_single_model(self, tmp_path):
        hub = tmp_path / "hub"
        hub.mkdir()
        _make_model_dir(hub, "bert-base-uncased", size=5000)
        stats = scan_cache(hub)
        assert stats.total_models == 1
        assert stats.total_size_bytes >= 5000
        assert stats.entries[0].model_id == "bert-base-uncased"

    def test_scan_multiple_models_sorted_by_size(self, tmp_path):
        hub = tmp_path / "hub"
        hub.mkdir()
        _make_model_dir(hub, "small-model", size=1000)
        _make_model_dir(hub, "large-model", size=10000)
        stats = scan_cache(hub)
        assert stats.total_models == 2
        assert stats.entries[0].model_id == "large-model"
        assert stats.entries[1].model_id == "small-model"

    def test_size_human(self, tmp_path):
        hub = tmp_path / "hub"
        hub.mkdir()
        _make_model_dir(hub, "test", size=5 * 1024 * 1024)
        stats = scan_cache(hub)
        assert "MB" in stats.entries[0].size_human

    def test_file_count(self, tmp_path):
        hub = tmp_path / "hub"
        hub.mkdir()
        _make_model_dir(hub, "test")
        stats = scan_cache(hub)
        assert stats.entries[0].file_count >= 2  # model.safetensors + config.json

    def test_ignores_non_model_dirs(self, tmp_path):
        hub = tmp_path / "hub"
        hub.mkdir()
        (hub / "some-other-dir").mkdir()
        (hub / "token").write_text("abc")
        stats = scan_cache(hub)
        assert stats.total_models == 0

    def test_ignores_symlinked_model_dirs(self, tmp_path):
        hub = tmp_path / "hub"
        hub.mkdir()
        external = tmp_path / "external"
        external.mkdir()
        (external / "model.safetensors").write_bytes(b"x" * 5000)
        (hub / "models--org--linked").symlink_to(external, target_is_directory=True)
        stats = scan_cache(hub)
        assert stats.total_models == 0
        assert stats.total_size_bytes == 0

    def test_model_id_parsing(self, tmp_path):
        hub = tmp_path / "hub"
        hub.mkdir()
        _make_model_dir(hub, "meta-llama/Llama-2-7b")
        stats = scan_cache(hub)
        assert stats.entries[0].model_id == "meta-llama/Llama-2-7b"

    def test_model_name_with_double_hyphen_is_preserved(self, tmp_path):
        hub = tmp_path / "hub"
        hub.mkdir()
        _make_model_dir(hub, "org/model--v2")
        stats = scan_cache(hub)
        assert stats.entries[0].model_id == "org/model--v2"


class TestCacheEntry:
    def test_size_human_gb(self):
        e = CacheEntry(
            model_id="test",
            path="/tmp",
            size_bytes=5 * 1024**3,
            file_count=1,
            last_accessed=0,
            last_modified=0,
        )
        assert "GB" in e.size_human

    def test_size_human_kb(self):
        e = CacheEntry(
            model_id="test",
            path="/tmp",
            size_bytes=5000,
            file_count=1,
            last_accessed=0,
            last_modified=0,
        )
        assert "KB" in e.size_human


class TestSymlinkedSnapshots:
    """Real HF layout: snapshots/<rev>/<file> are symlinks into blobs/ (same bytes)."""

    def _make_model(self, tmp_path, revisions=2):
        base = tmp_path / "models--org--model"
        (base / "blobs").mkdir(parents=True)
        (base / "refs").mkdir(parents=True)
        (base / "blobs" / "sha1").write_bytes(b"x" * 1000)
        (base / "refs" / "main").write_text("rev")
        for i in range(revisions):
            snap = base / "snapshots" / f"rev{i}"
            snap.mkdir(parents=True)
            (snap / "config.json").symlink_to("../../blobs/sha1")
        return base

    def test_blob_size_counted_once_not_per_revision(self, tmp_path):
        self._make_model(tmp_path, revisions=2)
        stats = scan_cache(tmp_path)
        assert stats.total_size_bytes == 1003  # blob (1000) + refs/main (3), not +1000 per revision

    def test_three_revisions_same_size(self, tmp_path):
        self._make_model(tmp_path, revisions=3)
        stats = scan_cache(tmp_path)
        assert stats.total_size_bytes == 1003
        assert stats.total_files == 5  # blob, ref, 3 snapshot links

    def test_broken_symlink_does_not_crash(self, tmp_path):
        base = self._make_model(tmp_path, revisions=1)
        (base / "snapshots" / "rev0" / "gone").symlink_to("../../blobs/missing")
        stats = scan_cache(tmp_path)
        assert stats.total_size_bytes == 1003  # broken link adds a file, no size, no crash


class TestSharedXetStore:
    """Current HF layout: model blobs are links to a cache-wide Xet store."""

    def _shared_model(self, hub, name, etag, store, ref="rev"):
        model = hub / f"models--{name.replace('/', '--')}"
        (model / "blobs").mkdir(parents=True)
        (model / "refs").mkdir(parents=True)
        (model / "refs" / "main").write_text(ref)
        (model / "blobs" / etag).symlink_to(os.path.relpath(store, model / "blobs"))
        snap = model / "snapshots" / "rev"
        snap.mkdir(parents=True)
        (snap / "config.json").symlink_to("../../blobs/" + etag)
        return model

    def test_shared_payload_is_counted_per_model_but_once_in_total(self, tmp_path):
        hub = tmp_path / "hub"
        store = hub / "blobs" / "ab" / ("a" * 64)
        store.parent.mkdir(parents=True)
        store.write_bytes(b"x" * 4000)
        self._shared_model(hub, "org/a", "etag-a", store, ref="aaaa")
        self._shared_model(hub, "org/b", "etag-b", store, ref="bb")

        stats = scan_cache(hub)
        assert stats.total_models == 2
        assert stats.total_size_bytes == 4000 + 4 + 2  # shared payload once + two refs
        sizes = {e.model_id: e.size_bytes for e in stats.entries}
        assert sizes == {"org/a": 4004, "org/b": 4002}

    def test_local_size_excludes_shared_payload(self, tmp_path):
        hub = tmp_path / "hub"
        store = hub / "blobs" / "cd" / ("b" * 64)
        store.parent.mkdir(parents=True)
        store.write_bytes(b"x" * 5000)
        self._shared_model(hub, "org/a", "etag-a", store, ref="rev")
        entry = scan_cache(hub).entries[0]
        assert entry.size_bytes == 5003
        assert entry.local_size_bytes == 3

    def test_shared_payload_atime_keeps_links_young(self, tmp_path):
        hub = tmp_path / "hub"
        store = hub / "blobs" / "ef" / ("c" * 64)
        store.parent.mkdir(parents=True)
        store.write_bytes(b"x" * 100)
        self._shared_model(hub, "org/a", "etag-a", store, ref="rev")
        old = time.time() - 90 * 86400
        fresh = time.time() - 60
        model = hub / "models--org--a"
        for path in [model, *model.rglob("*")]:
            os.utime(path, (old, old), follow_symlinks=False)
        os.utime(store, (fresh, fresh))
        entry = scan_cache(hub).entries[0]
        assert entry.last_accessed >= fresh - 1

    def test_legacy_local_size_matches_total_size(self, tmp_path):
        base = tmp_path / "models--org--model"
        (base / "blobs").mkdir(parents=True)
        (base / "blobs" / "sha1").write_bytes(b"x" * 1000)
        entry = scan_cache(tmp_path).entries[0]
        assert entry.size_bytes == entry.local_size_bytes == 1000

    def test_no_symlink_snapshot_files_are_still_counted(self, tmp_path):
        snapshot = tmp_path / "models--org--model" / "snapshots" / "rev"
        snapshot.mkdir(parents=True)
        (snapshot / "config.json").write_bytes(b"x" * 800)
        entry = scan_cache(tmp_path).entries[0]
        assert entry.size_bytes == entry.local_size_bytes == 800


class TestDefaultCacheDir:
    def test_hf_hub_cache_env_wins(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
        monkeypatch.delenv("HF_HOME", raising=False)
        monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
        assert default_cache_dir() == tmp_path / "hub"

    def test_legacy_huggingface_hub_cache_fallback(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HF_HUB_CACHE", raising=False)
        monkeypatch.delenv("HF_HOME", raising=False)
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
        monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "legacy"))
        assert default_cache_dir() == tmp_path / "legacy"

    def test_legacy_cache_beats_hf_home(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HF_HUB_CACHE", raising=False)
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
        monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(tmp_path / "legacy"))
        monkeypatch.setenv("HF_HOME", str(tmp_path / "home"))
        assert default_cache_dir() == tmp_path / "legacy"

    def test_hf_home_fallback(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HF_HUB_CACHE", raising=False)
        monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
        monkeypatch.setenv("HF_HOME", str(tmp_path))
        assert default_cache_dir() == tmp_path / "hub"

    def test_xdg_cache_home_fallback(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HF_HUB_CACHE", raising=False)
        monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
        monkeypatch.delenv("HF_HOME", raising=False)
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
        assert default_cache_dir() == tmp_path / "huggingface" / "hub"

    def test_scan_uses_env_default(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
        monkeypatch.delenv("HF_HOME", raising=False)
        monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
        base = tmp_path / "models--a--b"
        (base / "refs").mkdir(parents=True)
        (base / "refs" / "main").write_text("r")
        assert scan_cache(None).total_models == 1


class TestEmptyModelDirs:
    """A model directory with no files (interrupted download) must be dated by
    the directory itself, not epoch 0 — otherwise prune deletes it unconditionally."""

    def test_empty_dir_gets_real_timestamp(self, tmp_path):
        hub = tmp_path / "hub"
        hub.mkdir()
        d = hub / "models--org--broken"
        d.mkdir()
        stamp = time.time() - 3600
        os.utime(d, (stamp, stamp))  # reading the dir can bump atime; mtime is stable
        entry = scan_cache(hub).entries[0]
        assert entry.file_count == 0
        assert entry.size_bytes == 0
        assert entry.last_accessed == pytest.approx(stamp, abs=1)
        assert entry.last_modified == pytest.approx(stamp, abs=1)

    def test_empty_dir_is_not_reported_as_1970(self, tmp_path):
        import datetime

        hub = tmp_path / "hub"
        hub.mkdir()
        (hub / "models--org--broken").mkdir()
        entry = scan_cache(hub).entries[0]
        assert datetime.datetime.fromtimestamp(entry.last_accessed).year >= 2024


class TestSizeHuman:
    def test_small_total_is_not_rounded_to_zero_kb(self):
        stats = CacheStats(
            total_models=1, total_size_bytes=512, total_files=1, oldest_access=0, newest_access=0
        )
        assert stats.total_size_human == "512 B"

    def test_total_size_human_scales(self):
        def render(n):
            return CacheStats(
                total_models=1, total_size_bytes=n, total_files=1, oldest_access=0, newest_access=0
            ).total_size_human

        assert render(0) == "0 B"
        assert render(2048) == "2 KB"
        assert render(5 * 1024**2) == "5 MB"
        assert render(int(2.5 * 1024**3)) == "2.5 GB"
