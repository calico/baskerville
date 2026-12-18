"""zarr_layout aims each chunk at dataset.CHUNK_BYTES."""

import subprocess

import pytest

from baskerville.scripts.hound_data import zarr_layout
from .conftest import _hound_data


def test_large_examples_split_along_tracks():
    assert zarr_layout((812, 7776, 24576), "float16", 128) == ((1, 1944, 24576), None)


def test_small_examples_shard_within_write_jobs():
    shape = (2112, 757, 16384)
    assert zarr_layout(shape, "float16", 128) == ((1, 757, 16384), (4, 757, 16384))
    assert zarr_layout((812, 786432), "uint8", 128) == ((1, 786432), (128, 786432))
    assert zarr_layout((812, 786432), "uint8", 100) == ((1, 786432), (4, 786432))


def test_restart_rejects_changed_seqs_per_write(tmp_path_factory):
    """Jobs of a new size would race on shards and misread success files."""
    folds_dir = _hound_data(tmp_path_factory, "restart", "targets_sc3_me.txt")
    with pytest.raises(subprocess.CalledProcessError):
        _hound_data(
            tmp_path_factory,
            "restart",
            "targets_sc3_me.txt",
            "--restart",
            "--seqs_per_write",
            "64",
            folds_dir=folds_dir,
        )
