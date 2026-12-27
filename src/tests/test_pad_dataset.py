"""Tests for padded datasets (hound_data --pad), CovFace left overhang, and SeqDataset crop jitter."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
import zarr

from baskerville.dataset import SeqDataset, untransform_preds
from baskerville.gene_eval import GeneCoverage
from baskerville.scripts.hound_data_read import CovFace

DATA_DIR = Path(__file__).parent / "data"
needs_bedtools = pytest.mark.skipif(
    shutil.which("bedtools") is None, reason="requires bedtools"
)


def test_covface_read_negative_start_pads_left_zeros(tmp_path):
    """Negative padded starts prepend zeros instead of slicing from the end of the array."""
    w5 = tmp_path / "cov.w5"
    values = np.arange(1, 65, dtype=np.float16)
    with h5py.File(w5, "w") as f:
        f.create_dataset("chr1", data=values)

    cov = CovFace(str(w5))
    got = cov.read("chr1", -16, 32)
    assert got.shape == (48,)
    np.testing.assert_array_equal(got[:16], np.zeros(16, dtype=np.float16))
    np.testing.assert_array_equal(got[16:], values[:32])

    # Both left and right overhangs beyond a short contig
    got_both = cov.read("chr1", -8, 80)
    assert got_both.shape == (88,)
    np.testing.assert_array_equal(got_both[:8], np.zeros(8, dtype=np.float16))
    np.testing.assert_array_equal(got_both[8:72], values)
    np.testing.assert_array_equal(got_both[72:], np.zeros(16, dtype=np.float16))


def test_seq_dataset_pad_crop_and_augmentations(tmp_path):
    """SeqDataset auto-crops stored pad_bp, jitters in train mode, and honors augment_* flags."""
    seq_len_core = 32
    pool_width = 4
    pad_bp = 8
    pad_bins = pad_bp // pool_width
    stored_seq_len = seq_len_core + 2 * pad_bp
    stored_bins = stored_seq_len // pool_width

    (tmp_path / "statistics.json").write_text(
        json.dumps(
            {
                "seq_length": stored_seq_len,
                "target_length": stored_bins,
                "num_targets": 1,
                "pool_width": pool_width,
                "crop_bp": 0,
                "pad_bp": pad_bp,
            }
        )
    )
    pd.DataFrame(
        {"identifier": ["t0"], "strand_pair": [0], "description": ["RNA:t0"]}
    ).to_csv(tmp_path / "targets.txt", sep="\t")
    (tmp_path / "examples").mkdir()

    # Encode distinct nucleotide pattern (4-bp blocks of 0,1,2,3,...) and bin indices in target
    seq = np.repeat(np.arange(stored_bins, dtype=np.uint8) % 4, pool_width)
    tgt = np.arange(stored_bins, dtype=np.float16)[None, :]
    z = zarr.open_group(tmp_path / "examples" / "fold0.zarr", mode="w")
    z.create_array("sequence", data=seq[None, :])
    z.create_array("target", data=tgt[None, :, :])

    # Eval mode: center-cropped automatically without extra_crop_bp
    ds_eval = SeqDataset(str(tmp_path), split_label="fold0", mode="eval")
    assert ds_eval.data_pad_bp == pad_bp
    assert ds_eval.seq_length == seq_len_core
    assert ds_eval.target_length == seq_len_core // pool_width
    item_eval = ds_eval[0]
    assert item_eval.sequence.shape == (4, seq_len_core)
    np.testing.assert_array_equal(
        item_eval.coverage_targets.numpy(), tgt[:, pad_bins:-pad_bins]
    )

    # Extra cropping stacks cleanly on top of auto-cropped pad_bp
    ds_extra = SeqDataset(
        str(tmp_path),
        split_label="fold0",
        mode="eval",
        extra_crop_bp=4,
        extra_crop_bins=1,
    )
    assert ds_extra.seq_length == seq_len_core - 8
    assert ds_extra.target_length == seq_len_core // pool_width - 2
    np.testing.assert_array_equal(
        ds_extra[0].coverage_targets.numpy(), tgt[:, pad_bins + 1 : -(pad_bins + 1)]
    )

    # Train mode with augment_crop=False, augment_rc=False, augment_shift=0 matches eval exactly
    ds_fixed = SeqDataset(
        str(tmp_path),
        split_label="fold0",
        mode="train",
        augment_rc=False,
        augment_shift=0,
        augment_crop=False,
    )
    for _ in range(8):
        item = ds_fixed[0]
        assert torch.equal(item.sequence, item_eval.sequence)
        assert torch.equal(item.coverage_targets, item_eval.coverage_targets)

    # Train mode with augment_crop=True draws shifts across [-pad_bins, pad_bins] and aligns seq/targets
    ds_jitter = SeqDataset(
        str(tmp_path),
        split_label="fold0",
        mode="train",
        augment_rc=False,
        augment_shift=0,
        augment_crop=True,
    )
    np.random.seed(0)
    starts = set()
    for _ in range(60):
        item = ds_jitter[0]
        first_bin = int(item.coverage_targets[0, 0].item())
        starts.add(first_bin)
        expected_bins = np.arange(
            first_bin, first_bin + ds_jitter.target_length, dtype=np.float16
        )
        np.testing.assert_array_equal(item.coverage_targets[0].numpy(), expected_bins)
        # First 4 bases of sequence must encode first_bin % 4
        assert int(item.sequence[:, 0].argmax().item()) == first_bin % 4
    assert starts == set(range(0, 2 * pad_bins + 1))


@needs_bedtools
def test_hound_data_pad_end_to_end_and_gene_eval(tmp_path):
    """hound_data --pad builds padded zarr + unmap mask whose eval view matches --pad 0 and aligns GTF."""
    pad_bp = 128
    pool_width = 32
    seq_len = 16384
    umap_bed = tmp_path / "umap.bed"
    umap_bed.write_text("chrI\t0\t1000\nchrII\t50000\t52000\n")

    common = [
        sys.executable,
        "-m",
        "baskerville.scripts.hound_data",
        "--folds",
        "4",
        "--sample_pct",
        "0.05",
        "-l",
        str(seq_len),
        "--local",
        "-p",
        "2",
        "-w",
        str(pool_width),
        "-u",
        str(umap_bed),
        "--umap_clip",
        "0.5",
        "--seed",
        "44",
        "--fasta",
        str(DATA_DIR / "sc3.fa.gz"),
        "--targets_cov",
        str(DATA_DIR / "targets_sc3_me.txt"),
    ]
    plain_dir = tmp_path / "plain"
    pad_dir = tmp_path / "padded"
    subprocess.run([*common, "-o", str(plain_dir)], check=True)
    subprocess.run([*common, "--pad", str(pad_bp), "-o", str(pad_dir)], check=True)

    stats = json.loads((pad_dir / "statistics.json").read_text())
    assert stats["pad_bp"] == pad_bp
    assert stats["seq_length"] == seq_len + 2 * pad_bp
    assert stats["target_length"] == (seq_len + 2 * pad_bp) // pool_width

    # sequences.bed stays identical (unpadded), while mseqs_unmap.npy covers the padded bins
    assert (pad_dir / "sequences.bed").read_text() == (
        plain_dir / "sequences.bed"
    ).read_text()
    unmap_pad = np.load(pad_dir / "mseqs_unmap.npy")
    assert unmap_pad.shape[1] == stats["target_length"]

    # Eval-mode SeqDataset automatically center-crops pad_bp to match --pad 0
    ds_plain = SeqDataset(str(plain_dir), split_label="fold0", mode="eval")
    ds_pad = SeqDataset(str(pad_dir), split_label="fold0", mode="eval")
    assert ds_pad.seq_length == ds_plain.seq_length == seq_len
    assert ds_pad.target_length == ds_plain.target_length == seq_len // pool_width
    assert torch.equal(ds_pad[0].sequence, ds_plain[0].sequence)

    # GeneCoverage aligns sequences.bed with zero extra_crop_bp
    meta = ds_pad.targets_df.copy()
    meta["gene"] = 1
    model = SimpleNamespace(
        output_crop_bp=lambda: 0,
        model=SimpleNamespace(output_stride=pool_width),
        untransform_fn=untransform_preds,
    )
    args = SimpleNamespace(
        out_dir=tmp_path / "gene_out",
        genes_gtf=str(DATA_DIR / "sc3_genes.gtf"),
        span=False,
        pseudo_qtl=0.5,
        seq_step=1,
    )
    (tmp_path / "gene_out").mkdir()
    scorer_plain = GeneCoverage(ds_plain, model, meta, args)
    scorer_pad = GeneCoverage(ds_pad, model, meta, args)
    assert scorer_pad.ids == scorer_plain.ids
    assert np.array_equal(scorer_pad.sizes, scorer_plain.sizes)


def test_seq_dataset_rejects_non_positive_length_after_crop(tmp_path):
    """SeqDataset rejects pad_bp + extra_crop combinations leaving <= 0 length."""
    (tmp_path / "statistics.json").write_text(
        json.dumps(
            {
                "seq_length": 32,
                "target_length": 8,
                "num_targets": 1,
                "pool_width": 4,
                "crop_bp": 0,
                "pad_bp": 8,
            }
        )
    )
    pd.DataFrame(
        {"identifier": ["t0"], "strand_pair": [0], "description": ["RNA:t0"]}
    ).to_csv(tmp_path / "targets.txt", sep="\t")
    (tmp_path / "examples").mkdir()
    z = zarr.open_group(tmp_path / "examples" / "fold0.zarr", mode="w")
    z.create_array("sequence", data=np.zeros((1, 32), dtype=np.uint8))
    z.create_array("target", data=np.zeros((1, 1, 8), dtype=np.float16))

    with pytest.raises(ValueError, match="seq_length"):
        SeqDataset(str(tmp_path), split_label="fold0", mode="eval", extra_crop_bp=8)
    with pytest.raises(ValueError, match="target_length"):
        SeqDataset(str(tmp_path), split_label="fold0", mode="eval", extra_crop_bins=2)


def test_seq_dataset_gene_only_checks_empty_genes_after_crop(tmp_path):
    """A gene-only sequence whose exons lie solely in cropped flanks raises ValueError."""
    (tmp_path / "statistics.json").write_text(
        json.dumps(
            {
                "seq_length": 32,
                "target_length": 8,
                "num_targets": 0,
                "pool_width": 4,
                "crop_bp": 0,
                "pad_bp": 8,
            }
        )
    )
    (tmp_path / "examples").mkdir()
    z = zarr.open_group(tmp_path / "examples" / "fold0.zarr", mode="w")
    z.create_array("sequence", data=np.zeros((1, 32), dtype=np.uint8))
    z.create_array("gene_target", data=np.ones((1, 1, 1), dtype=np.float16))
    z.create_array("gene_presence", data=np.array([[True]]))
    # Gene occupies only the leftmost padded bin (removed by center crop [2:6])
    mask = np.zeros((1, 1, 8), dtype=bool)
    mask[0, 0, 0] = True
    z.create_array("gene_out_mask", data=mask)

    ds = SeqDataset(str(tmp_path), split_label="fold0", mode="eval")
    with pytest.raises(ValueError, match="Sequence 0 has no valid genes"):
        _ = ds[0]

    # Same check applies when cropped by extra_crop_bins without pad_bp
    (tmp_path / "statistics.json").write_text(
        json.dumps(
            {
                "seq_length": 32,
                "target_length": 8,
                "num_targets": 0,
                "pool_width": 4,
                "crop_bp": 0,
            }
        )
    )
    ds_extra = SeqDataset(
        str(tmp_path), split_label="fold0", mode="eval", extra_crop_bins=1
    )
    with pytest.raises(ValueError, match="Sequence 0 has no valid genes"):
        _ = ds_extra[0]


def test_hound_train_reads_augment_flags_from_train_params(tmp_path, monkeypatch):
    """hound_train reads augment_rc/shift/crop from params['train'], not params['model']."""
    from baskerville.scripts import hound_train

    params = {
        "train": {
            "augment_rc": False,
            "augment_shift": 3,
            "augment_crop": False,
        },
        "model": {
            "augment_rc": True,
            "augment_shift": 0,
            "augment_crop": True,
        },
    }
    params_file = tmp_path / "params.json"
    params_file.write_text(json.dumps(params))
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    out_dir = tmp_path / "out"

    seen = []

    class _FakeDataset:
        def __init__(self, *args, **kwargs):
            seen.append(kwargs)

    monkeypatch.setattr(hound_train.dataset, "discover_num_folds", lambda _: None)
    monkeypatch.setattr(hound_train.dataset, "SeqDataset", _FakeDataset)
    monkeypatch.setattr(hound_train.seqnn, "SeqNN", lambda *a, **kw: object())

    class _FakeTrainer:
        def __init__(self, *a, **kw):
            pass

        def fit(self, model):
            pass

    monkeypatch.setattr(hound_train.trainer, "Trainer", _FakeTrainer)
    monkeypatch.setattr(hound_train.train_gcs, "resolve_gcs_dest", lambda _: None)

    hound_train.main(["-o", str(out_dir), str(params_file), str(data_dir)])
    train_kwargs = [kw for kw in seen if kw.get("mode") == "train"]
    assert len(train_kwargs) == 1
    assert train_kwargs[0]["augment_rc"] is False
    assert train_kwargs[0]["augment_shift"] == 3
    assert train_kwargs[0]["augment_crop"] is False
