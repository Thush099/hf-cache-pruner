# hf-cache-pruner

Scan and prune HuggingFace model cache — reclaim disk space from unused models.

If you use [HuggingFace Transformers](https://github.com/huggingface/transformers), your `~/.cache/huggingface/hub` directory can grow to **hundreds of gigabytes**. Models downloaded for one experiment pile up and never get cleaned. `hf-cache-pruner` finds and removes them safely.

## What it does

- **Scan** — shows physical size of the model cache, model count, and access dates
  (each payload is counted once per model, and a shared Xet payload is counted
  once in the cache total even when several models link to it)
- **List** — shows every model sorted by logical size with last-access date
- **Prune** — deletes models not accessed in N days (with dry-run and confirmation)
- **Find** — search for a specific model in the cache

## Install

`hf-cache-pruner` is not published on PyPI yet, so `pip install hf-cache-pruner` will not
work. Install it from the repository instead:

```bash
pip install "hf-cache-pruner @ git+https://github.com/Thush099/hf-cache-pruner.git"
```

Or work from a clone (this is also the development setup):

```bash
git clone https://github.com/Thush099/hf-cache-pruner.git
cd hf-cache-pruner
pip install -e ".[dev]"
```

## Usage

### Scan cache

```bash
hf-cache-pruner scan
```

```
Models:   12
Size:     47.3 GB
Files:    89
Accessed: 2026-01-15 → 2026-11-28
```

### List models sorted by size

```bash
hf-cache-pruner list
```

```
    12.5 GB  2026-11-28  meta-llama/Llama-2-70b-hf
     8.2 GB  2026-10-15  meta-llama/Llama-2-13b-hf
     1.8 GB  2026-11-20  bert-base-uncased
   890 MB   2026-09-01  gpt2
```

### Find a model

```bash
hf-cache-pruner find llama
```

### Prune old models

```bash
# Dry run first — see what would be deleted
hf-cache-pruner prune --older-than 90 --dry-run

# Actually delete (with confirmation)
hf-cache-pruner prune --older-than 90

# Skip confirmation
hf-cache-pruner prune --older-than 90 --yes
```

`--older-than` must be zero or greater; negative values are rejected rather than
selecting the whole cache for deletion.

Sizes and freed totals always print in human units (`512 B`, `3 MB`, `1.4 GB`),
and a model directory with no files yet — an interrupted download — is aged by
the directory itself instead of epoch 0. A fresh empty directory is therefore not
selected by a normal `--older-than`; if the directory itself is older than the
cutoff, it is eligible for pruning.

Symlinked model directories are ignored rather than followed, so pruning cannot
escape the cache through a link.

On current HuggingFace caches, model `blobs/` entries can be symlinks into a
cache-wide Xet store. `list` reports each model's logical size, so a shared
payload appears in every model that links to it. `scan` sums physical files
reachable from model entries, counting a shared payload once; unlinked store
blobs are outside that total, and `scan` names them under `Unreferenced`.

Pruning deletes model directories, and then the store blobs no remaining model
links to — a payload is reclaimed in full once nothing references it, not only
when it is old enough, because `hf cache prune` decides when a dead payload
expires on a timer of its own rather than in answer to this command. `Freed`
counts regular-file bytes removed with those directories, plus the blobs that
reclaim frees. Shared Xet data a kept model still links is reported once (not
once per linked model) and left in place.

### Use a custom cache directory

```bash
hf-cache-pruner --cache-dir /path/to/huggingface/hub scan
```

With no `--cache-dir`, the cache location is resolved the same way
`huggingface_hub` does: `$HF_HUB_CACHE`, else `$HUGGINGFACE_HUB_CACHE`, else
`$HF_HOME/hub`, else `$XDG_CACHE_HOME/huggingface/hub`, else
`~/.cache/huggingface/hub`.

## Python API

```python
from hf_cache_pruner import scan_cache

stats = scan_cache()  # defaults to ~/.cache/huggingface/hub
print(f"{stats.total_models} models, {stats.total_size_human}")

for entry in stats.entries:
    print(f"  {entry.size_human:>8}  {entry.model_id}")
```

## Why this matters

- **Disk space** — HF models can be 10–70 GB each; unused ones waste massive storage
- **SSD health** — reducing cache writes extends SSD lifespan
- **Cost** — on cloud instances, disk costs money
- **Safety** — only deletes models not accessed in N days; dry-run mode prevents accidents

## Development

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

## License

MIT
