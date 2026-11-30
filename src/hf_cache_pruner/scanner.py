"""Core cache scanning logic."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path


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
        b = self.size_bytes
        if b >= 1024 ** 3:
            return f"{b / 1024 ** 3:.1f} GB"
        if b >= 1024 ** 2:
            return f"{b / 1024 ** 2:.0f} MB"
        if b >= 1024:
            return f"{b / 1024:.0f} KB"
        return f"{b} B"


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
        b = self.total_size_bytes
        if b >= 1024 ** 3:
            return f"{b / 1024 ** 3:.1f} GB"
        if b >= 1024 ** 2:
            return f"{b / 1024 ** 2:.0f} MB"
        return f"{b / 1024:.0f} KB"


def _dir_size(path: Path) -> tuple[int, int, float, float]:
    """Return (size_bytes, file_count, last_accessed, last_modified) for a directory."""
    size = 0
    count = 0
    last_acc = 0.0
    last_mod = 0.0
    for item in path.rglob("*"):
        if item.is_file():
            stat = item.stat()
            size += stat.st_size
            count += 1
            last_acc = max(last_acc, stat.st_atime)
            last_mod = max(last_mod, stat.st_mtime)
    return size, count, last_acc, last_mod


def scan_cache(cache_dir: str | Path | None = None) -> CacheStats:
    """Scan a HuggingFace cache directory and return statistics."""
    if cache_dir is None:
        cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    else:
        cache_dir = Path(cache_dir)

    if not cache_dir.exists():
        return CacheStats(total_models=0, total_size_bytes=0, total_files=0,
                         oldest_access=0, newest_access=0, entries=[])

    entries = []
    for item in sorted(cache_dir.iterdir()):
        if not item.is_dir() or not item.name.startswith("models--"):
            continue
        model_id = item.name.replace("models--", "").replace("--", "/")
        size, count, last_acc, last_mod = _dir_size(item)
        files = [str(f.relative_to(item)) for f in item.rglob("*") if f.is_file()]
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
