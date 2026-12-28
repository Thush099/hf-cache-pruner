"""Core cache scanning logic."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from stat import S_ISREG


def size_human(num_bytes: int) -> str:
    """Render a byte count compactly (B/KB/MB/GB)."""
    if num_bytes >= 1024**3:
        return f"{num_bytes / 1024**3:.1f} GB"
    if num_bytes >= 1024**2:
        return f"{num_bytes / 1024**2:.0f} MB"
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
    # Bytes that deleting this model directory actually removes. With shared
    # Xet blobs this is smaller than size_bytes; the shared payload stays.
    local_size_bytes: int = 0
    # Resolved (st_dev, st_ino) -> size for every payload reachable from this
    # model. Kept so prune output can count shared payloads once across models.
    # None means the caller supplied an entry without scanner data.
    payload_sizes: dict | None = field(default=None, repr=False, compare=False)

    @property
    def size_human(self) -> str:
        return size_human(self.size_bytes)


@dataclass
class SharedPayload:
    """A file in the cache-wide `<cache>/blobs` store that no model references.

    Shared Xet blobs live outside `models--*`, so no model entry ages them and
    `prune --older-than` never selects them; the CLI reports these instead.
    """

    size_bytes: int
    last_modified: float
    path: str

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


@dataclass
class _ModelScan:
    size_bytes: int
    local_size_bytes: int
    file_count: int
    last_accessed: float
    last_modified: float
    files: list
    payload_sizes: dict  # (st_dev, st_ino) -> size, deduplicated inside the model


def _scan_model_dir(path: Path) -> _ModelScan:
    """Measure one model directory without charging a payload twice.

    A legacy cache has real files in `blobs/` and snapshot symlinks pointing at
    them. A shared Xet cache has symlinks in `blobs/` pointing at
    `<cache>/blobs/<prefix>/<hash>`, and snapshot symlinks pointing at those.
    Count every resolved payload once per model, while `local_size_bytes` only
    covers regular files that removing this model directory actually frees.
    """
    payload_sizes: dict[tuple[int, int], int] = {}
    local_sizes: dict[tuple[int, int], int] = {}
    count = 0
    last_acc = 0.0
    last_mod = 0.0
    files: list[str] = []
    for item in path.rglob("*"):
        is_link = item.is_symlink()
        if not is_link and not item.is_file():
            continue
        stat = item.lstat()
        count += 1
        last_acc = max(last_acc, stat.st_atime)
        last_mod = max(last_mod, stat.st_mtime)
        files.append(str(item.relative_to(path)))
        if is_link:
            try:
                target_stat = item.stat()
            except OSError:
                continue  # broken or cyclic symlink: still a file entry, no payload
            if not S_ISREG(target_stat.st_mode):
                continue
            # Follow the payload's atime: reading a snapshot symlink updates the
            # blob, not the link, so link-only ages would look untouched and make
            # prune unsafe for shared Xet caches.
            last_acc = max(last_acc, target_stat.st_atime)
            key = (target_stat.st_dev, target_stat.st_ino)
            payload_sizes.setdefault(key, target_stat.st_size)
        else:
            key = (stat.st_dev, stat.st_ino)
            payload_sizes.setdefault(key, stat.st_size)
            local_sizes.setdefault(key, stat.st_size)
    if count == 0:
        # Empty model directory (e.g. an interrupted download). Fall back to the
        # directory's own mtime: returning 0.0 would date it 1970-01-01 and make
        # `prune --older-than N` delete it no matter what N is. Directory atime is
        # bumped by every scan on relatime mounts, so mtime is the stable choice.
        last_acc = last_mod = path.stat().st_mtime
    return _ModelScan(
        size_bytes=sum(payload_sizes.values()),
        local_size_bytes=sum(local_sizes.values()),
        file_count=count,
        last_accessed=last_acc,
        last_modified=last_mod,
        files=files,
        payload_sizes=payload_sizes,
    )


def _expand_path(value: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(value)))


def default_cache_dir() -> Path:
    """Resolve the HF hub cache the same way huggingface_hub does:
    HF_HUB_CACHE, else HUGGINGFACE_HUB_CACHE, else HF_HOME/hub, else
    XDG_CACHE_HOME/huggingface/hub, else ~/.cache/huggingface/hub."""
    if env := os.environ.get("HF_HUB_CACHE"):
        return _expand_path(env)
    if env := os.environ.get("HUGGINGFACE_HUB_CACHE"):
        return _expand_path(env)
    if home := os.environ.get("HF_HOME"):
        return _expand_path(home) / "hub"
    if xdg := os.environ.get("XDG_CACHE_HOME"):
        return _expand_path(xdg) / "huggingface" / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def scan_cache(cache_dir: str | Path | None = None) -> CacheStats:
    """Scan a HuggingFace cache directory and return statistics."""
    cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()

    if not cache_dir.exists():
        return CacheStats(
            total_models=0,
            total_size_bytes=0,
            total_files=0,
            oldest_access=0,
            newest_access=0,
            entries=[],
        )

    entries = []
    physical: dict[tuple[int, int], int] = {}
    for item in sorted(cache_dir.iterdir()):
        # Never follow a symlinked model directory: it may point outside the
        # cache, and shutil.rmtree() refuses to delete symlinks anyway.
        if item.is_symlink() or not item.is_dir() or not item.name.startswith("models--"):
            continue
        model_id = item.name.removeprefix("models--").replace("--", "/", 1)
        scan = _scan_model_dir(item)
        physical.update(scan.payload_sizes)
        entries.append(
            CacheEntry(
                model_id=model_id,
                path=str(item),
                size_bytes=scan.size_bytes,
                file_count=scan.file_count,
                last_accessed=scan.last_accessed,
                last_modified=scan.last_modified,
                files=scan.files,
                local_size_bytes=scan.local_size_bytes,
                payload_sizes=scan.payload_sizes,
            )
        )

    entries.sort(key=lambda e: e.size_bytes, reverse=True)
    # Cache-wide size is physical: shared Xet payloads count once, not once per
    # model that links to them. Per-model sizes stay logical (see README).
    total_size = sum(physical.values())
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
