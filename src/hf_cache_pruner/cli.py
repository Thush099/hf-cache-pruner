"""CLI for hf-cache-pruner."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
from pathlib import Path

from .scanner import SharedPayload, default_cache_dir, scan_cache, size_human


def _non_negative_int(value: str) -> int:
    """A day count: negative ages would select the entire cache for deletion."""
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return number


def _orphaned_blobs(
    cache_dir: Path,
    model_paths: list[str],
    kept_payloads: dict | None = None,
) -> list[SharedPayload]:
    """Payloads in `<cache>/blobs` that no model directory points at.

    Shared Xet blobs live outside `models--*`, so no model entry ages them and
    `prune --older-than` never selects them; find the dead ones by identity.
    `kept_payloads` maps (st_dev, st_ino) to size for models that stay; it is
    passed when entries came from the caller rather than from a fresh scan.
    """
    store = cache_dir / "blobs"
    if store.is_symlink() or not store.is_dir():
        return []
    referenced: set[tuple[int, int]] = set(kept_payloads or {})
    for model_path in model_paths:
        for item in Path(model_path).rglob("*"):
            try:
                stat = item.stat()
            except OSError:
                continue  # broken or vanishing symlink
            referenced.add((stat.st_dev, stat.st_ino))
    orphaned = []
    for item in store.rglob("*"):
        try:
            if item.is_symlink() or not item.is_file():
                continue
            stat = item.stat()
        except OSError:
            continue  # vanished or unreadable while scanning
        if (stat.st_dev, stat.st_ino) in referenced:
            continue
        orphaned.append(
            SharedPayload(
                size_bytes=stat.st_size,
                last_modified=stat.st_mtime,
                path=str(item),
            )
        )
    orphaned.sort(key=lambda blob: blob.last_modified)
    return orphaned


def _kept_store_size(cache_dir: Path, kept_payloads: dict) -> int:
    """Count cache-wide store bytes that are still linked by kept models."""
    store = cache_dir / "blobs"
    if store.is_symlink() or not store.is_dir():
        return 0
    total = 0
    seen: set[tuple[int, int]] = set()
    for item in store.rglob("*"):
        try:
            if item.is_symlink() or not item.is_file():
                continue
            stat = item.stat()
        except OSError:
            continue
        key = (stat.st_dev, stat.st_ino)
        if key in kept_payloads and key not in seen:
            total += kept_payloads[key]
            seen.add(key)
    return total


def _reclaim_orphaned_blobs(due: list[SharedPayload]) -> int:
    """Delete unreferenced store payloads; return how many were removed."""
    deleted = 0
    for blob in due:
        try:
            os.unlink(blob.path)
        except FileNotFoundError:
            continue  # `hf cache prune` or another run already removed it
        except OSError as exc:
            print(f"  Could not delete {blob.path}: {exc}", file=sys.stderr)
            continue
        print(f"  Deleted shared blob: {Path(blob.path).name}")
        deleted += 1
    return deleted


logger = logging.getLogger("hf_cache_pruner")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hf-cache-pruner",
        description="Scan and prune HuggingFace model cache — reclaim disk space.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="HuggingFace cache hub directory (default: $HF_HUB_CACHE, else $HF_HOME/hub, else ~/.cache/huggingface/hub)",
    )
    sub = parser.add_subparsers(dest="command")

    # scan
    sub.add_parser("scan", help="Show cache statistics")

    # list
    sub.add_parser("list", help="List models sorted by size")

    # prune
    prune = sub.add_parser("prune", help="Delete models not accessed in N days")
    prune.add_argument(
        "--older-than",
        type=_non_negative_int,
        required=True,
        help="Delete models not accessed in N days",
    )
    prune.add_argument(
        "--dry-run", action="store_true", help="Show what would be deleted without deleting"
    )
    prune.add_argument("--yes", action="store_true", help="Skip confirmation prompt")

    # find
    find = sub.add_parser("find", help="Find a specific model in cache")
    find.add_argument("query", help="Model name substring to search for")

    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    stats = scan_cache(args.cache_dir)

    if args.command == "scan":
        print(f"Models:   {stats.total_models}")
        print(f"Size:     {stats.total_size_human}")
        print(f"Files:    {stats.total_files}")
        if stats.total_models > 0:
            import datetime

            oldest = datetime.datetime.fromtimestamp(stats.oldest_access)
            newest = datetime.datetime.fromtimestamp(stats.newest_access)
            print(f"Accessed: {oldest.strftime('%Y-%m-%d')} → {newest.strftime('%Y-%m-%d')}")
        # Store blobs are outside every model entry, so they vanish from a
        # custom cache's `list` without trace; name them here.
        cache_dir = Path(args.cache_dir) if args.cache_dir else default_cache_dir()
        orphans = _orphaned_blobs(cache_dir, [e.path for e in stats.entries])
        if orphans:
            total = sum(blob.size_bytes for blob in orphans)
            print(
                f"Unreferenced: {size_human(total)} in {len(orphans)} shared blob(s) no model uses"
            )

    elif args.command == "list":
        if not stats.entries:
            print("Cache is empty.")
        else:
            for e in stats.entries:
                import datetime

                acc = datetime.datetime.fromtimestamp(e.last_accessed).strftime("%Y-%m-%d")
                print(f"  {e.size_human:>8}  {acc}  {e.model_id}")

    elif args.command == "prune":
        import datetime

        cutoff = datetime.datetime.now().timestamp() - (args.older_than * 86400)
        to_delete = [e for e in stats.entries if e.last_accessed < cutoff]
        logical_total = sum(e.size_bytes for e in to_delete)
        local_total = sum(e.local_size_bytes for e in to_delete)
        selected_payloads: dict = {}
        unknown_payload_data = False
        for e in to_delete:
            payload_sizes = getattr(e, "payload_sizes", None)
            if payload_sizes is None:
                unknown_payload_data = True
            else:
                selected_payloads.update(payload_sizes)
        if unknown_payload_data:
            # Backwards-compatible fallback for entries supplied without
            # scanner metadata (e.g. by API callers).
            shared_total = logical_total - local_total
        else:
            # A shared Xet payload may be linked from several selected models.
            # Deduplicate it before reporting what remains after their removal.
            shared_total = max(0, sum(selected_payloads.values()) - local_total)
        cache_dir = Path(args.cache_dir) if args.cache_dir else default_cache_dir()
        # `hf cache prune` reclaims a dead shared payload on its own schedule;
        # this tool only ages models, so an unreferenced blob can sit there for
        # good. Surface it when the remaining models do not link to it.
        kept_payloads: dict = {}
        for e in stats.entries:
            if e.last_accessed >= cutoff:
                kept_payloads.update(getattr(e, "payload_sizes", None) or {})
        orphaned = _orphaned_blobs(cache_dir, [], kept_payloads)
        if not to_delete:
            print("Nothing to prune.")
            if orphaned:
                total = sum(blob.size_bytes for blob in orphaned)
                print(
                    f"{size_human(total)} of shared Xet data is not referenced by any "
                    "model; run `hf cache prune` to reclaim it."
                )
            return 0
        print(
            f"Found {len(to_delete)} model(s) not accessed in {args.older_than} days ({size_human(logical_total)})"
        )
        for e in to_delete:
            print(f"  {e.size_human:>8}  {e.model_id}")
        if shared_total > 0:
            print(
                f"  ({size_human(shared_total)} is shared Xet data and is not freed by deleting a model directory)"
            )
        for blob in orphaned:
            print(
                f"  {blob.size_human:>8}  (shared blob no kept model references: {Path(blob.path).name})"
            )
        if args.dry_run:
            print("(dry run — nothing deleted)")
            return 0
        if not args.yes:
            try:
                answer = input("Delete these models? [y/N] ").strip().lower()
            except EOFError:
                # Piped/CI invocation with no stdin: abort instead of a traceback.
                answer = ""
            if answer != "y":
                print("Aborted.")
                return 0
        for e in to_delete:
            shutil.rmtree(e.path)
            print(f"  Deleted: {e.model_id}")
        print(f"Freed {size_human(local_total)} from model directories")
        # Payloads this run detached from every model are reclaimed in full, not
        # just the ones old enough; what a kept model still links is left for
        # `hf cache prune` to expire.
        reclaimed = _reclaim_orphaned_blobs(orphaned)
        if reclaimed:
            total = sum(blob.size_bytes for blob in orphaned)
            print(f"Freed {size_human(total)} from {reclaimed} unreferenced shared blob(s)")
        remaining = _kept_store_size(cache_dir, kept_payloads)
        if remaining > 0:
            print(
                f"{size_human(remaining)} of shared Xet data is still linked by a kept "
                "model; run `hf cache prune` to reclaim it once it expires."
            )

    elif args.command == "find":
        matches = [e for e in stats.entries if args.query.lower() in e.model_id.lower()]
        if not matches:
            print(f"No models matching '{args.query}'")
            return 1
        for e in matches:
            print(f"  {e.size_human:>8}  {e.model_id}  ({e.file_count} files)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
