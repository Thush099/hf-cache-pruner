"""Scan and prune HuggingFace model cache — reclaim disk space from unused models."""

from .scanner import CacheEntry, CacheStats, default_cache_dir, scan_cache

__all__ = ["scan_cache", "default_cache_dir", "CacheEntry", "CacheStats"]
