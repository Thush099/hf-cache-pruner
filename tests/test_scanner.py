"""Tests for hf-cache-pruner scanner."""
import os
import time
import pytest
from pathlib import Path
from hf_cache_pruner import scan_cache, CacheEntry, CacheStats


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

    def test_model_id_parsing(self, tmp_path):
        hub = tmp_path / "hub"
        hub.mkdir()
        _make_model_dir(hub, "meta-llama/Llama-2-7b")
        stats = scan_cache(hub)
        assert stats.entries[0].model_id == "meta-llama/Llama-2-7b"


class TestCacheEntry:
    def test_size_human_gb(self):
        e = CacheEntry(model_id="test", path="/tmp", size_bytes=5 * 1024**3,
                       file_count=1, last_accessed=0, last_modified=0)
        assert "GB" in e.size_human

    def test_size_human_kb(self):
        e = CacheEntry(model_id="test", path="/tmp", size_bytes=5000,
                       file_count=1, last_accessed=0, last_modified=0)
        assert "KB" in e.size_human
