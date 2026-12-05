"""CLI for hf-cache-pruner."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from .scanner import scan_cache, size_human


def _non_negative_int(value: str) -> int:
    """A day count: negative ages would select the entire cache for deletion."""
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hf-cache-pruner",
        description="Scan and prune HuggingFace model cache — reclaim disk space.",
    )
    parser.add_argument("--cache-dir", default=None,
                        help="HuggingFace cache hub directory (default: $HF_HUB_CACHE, else $HF_HOME/hub, else ~/.cache/huggingface/hub)")
    sub = parser.add_subparsers(dest="command")

    # scan
    sub.add_parser("scan", help="Show cache statistics")

    # list
    sub.add_parser("list", help="List models sorted by size")

    # prune
    prune = sub.add_parser("prune", help="Delete models not accessed in N days")
    prune.add_argument("--older-than", type=_non_negative_int, required=True,
                       help="Delete models not accessed in N days")
    prune.add_argument("--dry-run", action="store_true",
                       help="Show what would be deleted without deleting")
    prune.add_argument("--yes", action="store_true",
                       help="Skip confirmation prompt")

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

    elif args.command == "list":
        if not stats.entries:
            print("Cache is empty.")
        else:
            for e in stats.entries:
                import datetime
                acc = datetime.datetime.fromtimestamp(e.last_accessed).strftime('%Y-%m-%d')
                print(f"  {e.size_human:>8}  {acc}  {e.model_id}")

    elif args.command == "prune":
        import datetime
        cutoff = datetime.datetime.now().timestamp() - (args.older_than * 86400)
        to_delete = [e for e in stats.entries if e.last_accessed < cutoff]
        if not to_delete:
            print("Nothing to prune.")
            return 0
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
        print(f"Found {len(to_delete)} model(s) not accessed in {args.older_than} days ({size_human(logical_total)})")
        for e in to_delete:
            print(f"  {e.size_human:>8}  {e.model_id}")
        if shared_total > 0:
            print(f"  ({size_human(shared_total)} is shared Xet data and is not freed by deleting a model directory)")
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
        if shared_total > 0:
            print(f"{size_human(shared_total)} of shared Xet data remains; run `hf cache prune` to reclaim unreferenced shared blobs.")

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
