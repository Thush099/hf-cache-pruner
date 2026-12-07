"""Tests for the hf-cache-pruner CLI (scan/list/prune/find)."""
import os
import time
from pathlib import Path

import pytest

from hf_cache_pruner.cli import main
from hf_cache_pruner.scanner import CacheEntry, CacheStats


def _model_dir(hub, name, age_days=0, size=2000):
    d = hub / f"models--{name.replace('/', '--')}"
    d.mkdir(parents=True)
    f = d / "model.safetensors"
    f.write_bytes(b"x" * size)
    if age_days:
        stamp = time.time() - age_days * 86400
        os.utime(f, (stamp, stamp))
        os.utime(d, (stamp, stamp))
    return d


def _shared_model(hub, name, store, age_days=90):
    model = hub / f"models--{name.replace('/', '--')}"
    (model / "blobs").mkdir(parents=True)
    (model / "refs").mkdir(parents=True)
    (model / "refs" / "main").write_text("rev")
    (model / "blobs" / "etag").symlink_to(os.path.relpath(store, model / "blobs"))
    snapshot = model / "snapshots" / "rev"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").symlink_to("../../blobs/etag")
    stamp = time.time() - age_days * 86400
    for path in [model, *model.rglob("*")]:
        os.utime(path, (stamp, stamp), follow_symlinks=False)
    return model


@pytest.fixture()
def hub(tmp_path):
    h = tmp_path / "hub"
    h.mkdir()
    return h


class TestScanAndList:
    def test_scan_empty_cache(self, hub, capsys):
        assert main(["--cache-dir", str(hub), "scan"]) == 0
        out = capsys.readouterr().out
        assert "Models:   0" in out
        assert "Accessed:" not in out

    def test_scan_reports_totals(self, hub, capsys):
        _model_dir(hub, "org/model", size=3000)
        assert main(["--cache-dir", str(hub), "scan"]) == 0
        out = capsys.readouterr().out
        assert "Models:   1" in out
        assert "Files:    1" in out
        assert "KB" in out or "B" in out

    def test_list_empty_cache(self, hub, capsys):
        assert main(["--cache-dir", str(hub), "list"]) == 0
        assert "Cache is empty." in capsys.readouterr().out

    def test_list_shows_size_and_date(self, hub, capsys):
        _model_dir(hub, "org/model", age_days=10)
        assert main(["--cache-dir", str(hub), "list"]) == 0
        out = capsys.readouterr().out
        assert "org/model" in out
        assert "1970" not in out

    def test_no_command_prints_help(self, capsys):
        assert main([]) == 0
        assert "usage:" in capsys.readouterr().out


class TestPrune:
    def test_unreferenced_shared_payload_is_reclaimed_and_not_claimed_as_freed(self, hub, capsys, monkeypatch):
        store = hub / "blobs" / "ab" / ("a" * 64)
        store.parent.mkdir(parents=True)
        store.write_bytes(b"x" * 4000)
        model = hub / "models--org--old"
        (model / "blobs").mkdir(parents=True)
        (model / "refs").mkdir(parents=True)
        (model / "refs" / "main").write_text("rev")
        (model / "blobs" / "etag").symlink_to(os.path.relpath(store, model / "blobs"))
        (model / "snapshots" / "rev").mkdir(parents=True)
        (model / "snapshots" / "rev" / "config.json").symlink_to("../../blobs/etag")
        entry = CacheEntry(
            model_id="org/old", path=str(model), size_bytes=4003, file_count=3,
            last_accessed=0, last_modified=0, local_size_bytes=3,
        )
        stats = CacheStats(
            total_models=1, total_size_bytes=4003, total_files=3,
            oldest_access=0, newest_access=0, entries=[entry],
        )
        monkeypatch.setattr("hf_cache_pruner.cli.scan_cache", lambda _: stats)

        assert main(["--cache-dir", str(hub), "prune", "--older-than", "30", "--yes"]) == 0
        out = capsys.readouterr().out
        assert not model.exists()
        # Nothing references the store payload anymore, so it is reclaimed
        # instead of being left behind with advice that reclaims nothing.
        assert not store.exists()
        assert "Freed 3 B from model directories" in out
        assert "Freed 4 KB from 1 unreferenced shared blob(s)" in out
        assert "run `hf cache prune`" not in out

    def test_shared_payload_is_counted_once_in_prune_report(self, hub, capsys):
        store = hub / "blobs" / "ab" / ("a" * 64)
        store.parent.mkdir(parents=True)
        store.write_bytes(b"x" * 4000)
        old = time.time() - 90 * 86400
        os.utime(store, (old, old))
        _shared_model(hub, "org/a", store, age_days=90)
        _shared_model(hub, "org/b", store, age_days=80)

        assert main(["--cache-dir", str(hub), "prune", "--older-than", "30",
                     "--dry-run"]) == 0
        out = capsys.readouterr().out
        assert "Found 2 model(s)" in out
        assert "4 KB is shared Xet data" in out
        assert "8 KB is shared Xet data" not in out

    def test_nothing_to_prune_keeps_fresh_models(self, hub, capsys):
        d = _model_dir(hub, "org/fresh")
        assert main(["--cache-dir", str(hub), "prune", "--older-than", "30"]) == 0
        assert "Nothing to prune." in capsys.readouterr().out
        assert d.exists()

    def test_dry_run_lists_but_does_not_delete(self, hub, capsys):
        d = _model_dir(hub, "org/old", age_days=90)
        assert main(["--cache-dir", str(hub), "prune", "--older-than", "30",
                     "--dry-run"]) == 0
        out = capsys.readouterr().out
        assert "Found 1 model(s)" in out
        assert "dry run" in out
        assert d.exists()

    def test_yes_deletes_and_reports_freed_in_human_units(self, hub, capsys):
        d = _model_dir(hub, "org/old", age_days=90, size=3 * 1024 * 1024)
        assert main(["--cache-dir", str(hub), "prune", "--older-than", "30",
                     "--yes"]) == 0
        out = capsys.readouterr().out
        assert not d.exists()
        assert "Deleted: org/old" in out
        assert "Freed 3 MB" in out

    def test_prompt_abort_keeps_models(self, hub, capsys, monkeypatch):
        d = _model_dir(hub, "org/old", age_days=90)
        monkeypatch.setattr("builtins.input", lambda _prompt: "n")
        assert main(["--cache-dir", str(hub), "prune", "--older-than", "30"]) == 0
        assert "Aborted." in capsys.readouterr().out
        assert d.exists()

    def test_missing_stdin_aborts_instead_of_traceback(self, hub, capsys, monkeypatch):
        def no_stdin(_prompt):
            raise EOFError("EOF when reading a line")

        monkeypatch.setattr("builtins.input", no_stdin)
        d = _model_dir(hub, "org/old", age_days=90)
        assert main(["--cache-dir", str(hub), "prune", "--older-than", "30"]) == 0
        assert "Aborted." in capsys.readouterr().out
        assert d.exists()

    def test_negative_age_rejected_without_deleting(self, hub, capsys):
        d = _model_dir(hub, "org/old", age_days=90)
        with pytest.raises(SystemExit) as exc:
            main(["--cache-dir", str(hub), "prune", "--older-than", "-1", "--yes"])
        assert exc.value.code == 2
        assert "must be zero or greater" in capsys.readouterr().err
        assert d.exists()

    def test_fresh_empty_model_dir_survives_prune(self, hub, capsys):
        # Regression: an empty model dir used to report epoch 0 and be deleted
        # even with a large --older-than, whatever its real age.
        d = hub / "models--org--empty"
        d.mkdir()
        assert main(["--cache-dir", str(hub), "prune", "--older-than", "30"]) == 0
        assert "Nothing to prune." in capsys.readouterr().out
        assert d.exists()

    def test_old_empty_model_dir_is_eligible_for_pruning(self, hub, capsys):
        d = hub / "models--org--empty"
        d.mkdir()
        stamp = time.time() - 90 * 86400
        os.utime(d, (stamp, stamp))  # age the directory itself, not a file
        assert main(["--cache-dir", str(hub), "prune", "--older-than", "30",
                     "--dry-run"]) == 0
        out = capsys.readouterr().out
        assert "Found 1 model(s)" in out
        assert "org/empty" in out
        assert d.exists()

    def test_symlinked_model_dir_is_not_pruned(self, hub, tmp_path, capsys):
        external = tmp_path / "external"
        external.mkdir()
        payload = external / "model.safetensors"
        payload.write_bytes(b"x" * 2000)
        link = hub / "models--org--linked"
        link.symlink_to(external, target_is_directory=True)

        assert main(["--cache-dir", str(hub), "prune", "--older-than", "0",
                     "--yes"]) == 0
        assert "Nothing to prune." in capsys.readouterr().out
        assert link.is_symlink()
        assert payload.exists()


class TestFind:
    def test_find_match(self, hub, capsys):
        _model_dir(hub, "bert-base-uncased")
        assert main(["--cache-dir", str(hub), "find", "BERT"]) == 0
        assert "bert-base-uncased" in capsys.readouterr().out

    def test_find_miss_exits_1(self, hub, capsys):
        assert main(["--cache-dir", str(hub), "find", "nope"]) == 1
        assert "No models matching" in capsys.readouterr().out


def _age_link_targets(root, age_days):
    """Backdate payloads the links under `root` resolve to, links included.

    A model that just stopped using a blob leaves both the link and the blob
    untouched at their real ages, so this reproduces "nobody touched it".
    """
    stamp = time.time() - age_days * 86400
    for path in Path(root).rglob("*"):
        if path.is_symlink():
            try:
                os.utime(path, (stamp, stamp))  # follow: the payload itself
            except OSError:
                pass


def _age_tree(root, age_days):
    """Backdate a model directory, but not the payloads its links resolve to.

    Reading through a snapshot link updates the blob's atime while the link keeps
    its own, which is how the scanner tells how recently a shared payload was
    used. Backdating the links therefore still leaves a model looking fresh
    whenever it shares a payload with a recently used one.
    """
    stamp = time.time() - age_days * 86400
    for path in [root, *Path(root).rglob("*")]:
        os.utime(path, (stamp, stamp), follow_symlinks=False)


def _store_blob(hub, size=4096, age_days=0):
    """A cache-wide Xet payload, the layout `hf cache prune` manages."""
    blob = hub / "blobs" / "ab" / ("a" * 64)
    blob.parent.mkdir(parents=True, exist_ok=True)
    blob.write_bytes(b"x" * size)
    if age_days:
        stamp = time.time() - age_days * 86400
        os.utime(blob, (stamp, stamp))
    return blob


def _model_linking(hub, name, blob, age_days=0):
    """A model whose snapshot files resolve to a cache-wide store blob."""
    model = hub / f"models--{name.replace('/', '--')}"
    (model / "blobs").mkdir(parents=True)
    (model / "refs").mkdir(parents=True)
    (model / "refs" / "main").write_text("rev")
    (model / "blobs" / "etag").symlink_to(os.path.relpath(blob, model / "blobs"))
    snapshot = model / "snapshots" / "rev"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").symlink_to("../../blobs/etag")
    if age_days:
        _age_tree(model, age_days)
        # Unused by definition: this model is the only one linking the payload.
        _age_link_targets(model, age_days)
    return model


class TestSharedStoreReclaim:
    """Shared blobs live outside every model dir, so only keepers can protect
    them. `prune` used to leave them behind while advising `hf cache prune`,
    which reclaims a dead payload on a schedule of its own -- never here."""

    def test_pruning_the_last_model_reclaims_its_store_blob(self, hub, capsys):
        blob = _store_blob(hub)
        _model_linking(hub, "org/old", blob, age_days=90)
        assert main(["--cache-dir", str(hub), "prune", "--older-than", "30", "--yes"]) == 0
        out = capsys.readouterr().out
        assert not blob.exists()
        assert "Freed 4 KB from 1 unreferenced shared blob(s)" in out
        assert "hf cache prune" not in out

    def test_store_blob_linked_by_a_kept_model_survives(self, hub, capsys):
        blob = _store_blob(hub)
        _model_linking(hub, "org/old", blob, age_days=90)
        kept = _model_linking(hub, "org/keep", blob)
        assert main(["--cache-dir", str(hub), "prune", "--older-than", "30", "--yes"]) == 0
        out = capsys.readouterr().out
        assert blob.exists()
        assert kept.exists()
        assert (kept / "snapshots" / "rev" / "config.json").exists()
        assert "still linked by a kept model" in out

    def test_store_blob_no_model_links_is_reported(self, hub, capsys):
        blob = _store_blob(hub, age_days=90)
        kept = _model_dir(hub, "org/keep", size=512)
        assert main(["--cache-dir", str(hub), "prune", "--older-than", "30", "--dry-run"]) == 0
        out = capsys.readouterr().out
        assert "Nothing to prune." in out
        assert "4 KB of shared Xet data is not referenced by any model" in out
        assert blob.exists()
        assert kept.exists()

    def test_dry_run_lists_store_blob_without_deleting_it(self, hub, capsys):
        blob = _store_blob(hub)
        model = _model_linking(hub, "org/old", blob, age_days=90)
        assert main(["--cache-dir", str(hub), "prune", "--older-than", "30", "--dry-run"]) == 0
        out = capsys.readouterr().out
        assert "shared blob no kept model references" in out
        assert model.exists()
        assert blob.exists()

    def test_scan_names_unreferenced_store_data(self, hub, capsys):
        blob = _store_blob(hub)
        assert main(["--cache-dir", str(hub), "scan"]) == 0
        out = capsys.readouterr().out
        assert "Unreferenced: 4 KB in 1 shared blob(s) no model uses" in out
        assert blob.exists()

    def test_store_payload_identical_to_a_model_file_is_not_reclaimed(self, hub, capsys):
        # A hardlinked store entry shares an inode with the model's own copy, so
        # model data must never be mistaken for a dead blob.
        kept = _model_dir(hub, "org/keep", size=512)
        blob = hub / "blobs" / "ab" / ("a" * 64)
        blob.parent.mkdir(parents=True)
        os.link(kept / "model.safetensors", blob)
        old = _model_dir(hub, "org/old", size=256, age_days=90)
        assert main(["--cache-dir", str(hub), "prune", "--older-than", "30", "--dry-run"]) == 0
        out = capsys.readouterr().out
        assert "org/old" in out
        assert "shared blob no kept model references" not in out
