"""Core cache scanning logic."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def size_human(num_bytes: int) -> str:
    """Render a byte count compactly (B/KB/MB/GB)."""
    if num_bytes >= 1024 ** 3:
        return f"{num_bytes / 1024 ** 3:.1f} GB"
    if num_bytes >= 1024 ** 2:
        return f"{num_bytes / 1024 ** 2:.0f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.0f} KB"
    return f"{num_bytes} B"


@dataclass
class CacheEntry:
    """One model in the HuggingFace cache."""
    model_id: str
    path: str
    size_bytes: int
    file_count: int
    last_accessed: float  # Unix timestamp
    last_modified: float
    files: list = field(default_factory=list)

    @property
    def size_human(self) -> str:
        return size_human(self.size_bytes)


@dataclass
class CacheStats:
    total_models: int
    total_size_bytes: int
    total_files: int
    oldest_access: float
    newest_access: float
    entries: list = field(default_factory=list)

    @property
    def total_size_human(self) -> str:
        return size_human(self.total_size_bytes)


def _scan_model_dir(path: Path) -> tuple[int, int, float, float, list[str]]:
    """Return (size_bytes, file_count, last_accessed, last_modified, files) for a model dir.

    Snapshot entries are symlinks into the model's own blobs/ directory, so they
    are counted as files but contribute no size — following them would charge
    every blob once per revision that references it.
    """
    size = 0
    count = 0
    last_acc = 0.0
    last_mod = 0.0
    files: list[str] = []
    for item in path.rglob("*"):
        is_link = item.is_symlink()
        if not is_link and not item.is_file():
            continue
        stat = item.lstat()
        if not is_link:
            size += stat.st_size
        count += 1
        last_acc = max(last_acc, stat.st_atime)
        last_mod = max(last_mod, stat.st_mtime)
        files.append(str(item.relative_to(path)))
    if count == 0:
        # Empty model directory (e.g. an interrupted download). Fall back to the
        # directory's own mtime: returning 0.0 would date it 1970-01-01 and make
        # `prune --older-than N` delete it no matter what N is. Directory atime is
        # bumped by every scan on relatime mounts, so mtime is the stable choice.
        last_acc = last_mod = path.stat().st_mtime
    return size, count, last_acc, last_mod, files


def default_cache_dir() -> Path:
    """Resolve the HF hub cache the same way huggingface_hub does:
    HF_HUB_CACHE, else HF_HOME/hub, else ~/.cache/huggingface/hub."""
    if env := os.environ.get("HF_HUB_CACHE"):
        return Path(env).expanduser()
    if home := os.environ.get("HF_HOME"):
        return Path(home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def scan_cache(cache_dir: str | Path | None = None) -> CacheStats:
    """Scan a HuggingFace cache directory and return statistics."""
    cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()

    if not cache_dir.exists():
        return CacheStats(total_models=0, total_size_bytes=0, total_files=0,
                         oldest_access=0, newest_access=0, entries=[])

    entries = []
    for item in sorted(cache_dir.iterdir()):
        if not item.is_dir() or not item.name.startswith("models--"):
            continue
        model_id = item.name.replace("models--", "").replace("--", "/")
        size, count, last_acc, last_mod, files = _scan_model_dir(item)
        entries.append(CacheEntry(
            model_id=model_id,
            path=str(item),
            size_bytes=size,
            file_count=count,
            last_accessed=last_acc,
            last_modified=last_mod,
            files=files,
        ))

    entries.sort(key=lambda e: e.size_bytes, reverse=True)
    total_size = sum(e.size_bytes for e in entries)
    total_files = sum(e.file_count for e in entries)
    oldest = min((e.last_accessed for e in entries), default=0)
    newest = max((e.last_accessed for e in entries), default=0)

    return CacheStats(
        total_models=len(entries),
        total_size_bytes=total_size,
        total_files=total_files,
        oldest_access=oldest,
        newest_access=newest,
        entries=entries,
    )
