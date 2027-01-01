"""Tests for SeqDataset auto-cropping (seq_length < stored), crop-jitter, and augment_* wiring."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import zarr

from baskerville.dataset import SeqDataset, untransform_preds
from baskerville.gene_eval import GeneCoverage

DATA_DIR = Path(__file__).parent / "data"
needs_bedtools = pytest.mark.skipif(
    shutil.which("bedtools") is None, reason="requires bedtools"
)


def _write_synthetic_dataset(
    root: Path,
    *,
    stored_seq_len: int = 48,
    pool_width: int = 4,
    crop_bp: int = 0,
    num_targets: int = 1,
    include_genes: bool = False,
    gene_bin: int | None = None,
):
    stored_bins = (stored_seq_len - 2 * crop_bp) // pool_width
    (root / "statistics.json").write_text(
        json.dumps(
            {
                "seq_length": stored_seq_len,
                "target_length": stored_bins,
                "num_targets": num_targets,
                "pool_width": pool_width,
                "crop_bp": crop_bp,
            }
        )
    )
    if num_targets > 0:
        pd.DataFrame(
            {
                "identifier": [f"t{i}" for i in range(num_targets)],
                "strand_pair": list(range(num_targets)),
                "description": [f"RNA:t{i}" for i in range(num_targets)],
            }
        ).to_csv(root / "targets.txt", sep="\t")
    (root / "examples").mkdir(exist_ok=True)
    n_seq_bins = stored_seq_len // pool_width
    seq = np.repeat(np.arange(n_seq_bins, dtype=np.uint8) % 4, pool_width)
    tgt = np.arange(stored_bins, dtype=np.float16)[None, :]
    if num_targets > 1:
        tgt = np.repeat(tgt, num_targets, axis=0)
    z = zarr.open_group(root / "examples" / "fold0.zarr", mode="w")
    z.create_array("sequence", data=seq[None, :])
    if num_targets > 0:
        z.create_array("target", data=tgt[None, :, :])
    if include_genes:
        z.create_array("gene_target", data=np.ones((1, 1, 1), dtype=np.float16))
        z.create_array("gene_presence", data=np.array([[True]]))
        mask = np.zeros((1, 1, stored_bins), dtype=bool)
        if gene_bin is not None:
            mask[0, 0, gene_bin] = True
        else:
            mask[0, 0, stored_bins // 2] = True
        z.create_array("gene_out_mask", data=mask)
    return seq, tgt


def test_seq_dataset_auto_crop_and_augmentations(tmp_path):
    """SeqDataset auto-derives extra_crop from seq_length, center-crops by default, and jitters when augment_crop=True."""
    seq_len_model = 32
    pool_width = 4
    margin_bp = 8
    margin_bins = margin_bp // pool_width
    stored_seq_len = seq_len_model + 2 * margin_bp
    _, tgt = _write_synthetic_dataset(
        tmp_path,
        stored_seq_len=stored_seq_len,
        pool_width=pool_width,
        include_genes=True,
        gene_bin=margin_bins + 3,
    )

    # Eval mode: auto-derives extra_crop_bp and extra_crop_bins from seq_length
    ds_eval = SeqDataset(
        str(tmp_path), split_label="fold0", mode="eval", seq_length=seq_len_model
    )
    assert ds_eval.extra_crop_bp == margin_bp
    assert ds_eval.extra_crop_bins == margin_bins
    assert ds_eval.seq_length == seq_len_model
    assert ds_eval.target_length == seq_len_model // pool_width
    item_eval = ds_eval[0]
    assert item_eval.sequence.shape == (4, seq_len_model)
    np.testing.assert_array_equal(
        item_eval.coverage_targets.numpy(), tgt[:, margin_bins:-margin_bins]
    )
    assert item_eval.gene_out_mask[0, 3].item() is True

    # Train mode default (augment_crop=False) keeps deterministic center-cropping
    ds_default = SeqDataset(
        str(tmp_path),
        split_label="fold0",
        mode="train",
        seq_length=seq_len_model,
        augment_rc=False,
        augment_shift=0,
    )
    assert ds_default.augment_crop is False
    for _ in range(8):
        item = ds_default[0]
        assert torch.equal(item.sequence, item_eval.sequence)
        assert torch.equal(item.coverage_targets, item_eval.coverage_targets)
        assert torch.equal(item.gene_out_mask, item_eval.gene_out_mask)

    # Train mode with augment_crop=True draws shifts across [-margin_bins, +margin_bins]
    # and slices sequence, coverage targets, and gene_out_mask in lockstep
    ds_jitter = SeqDataset(
        str(tmp_path),
        split_label="fold0",
        mode="train",
        seq_length=seq_len_model,
        augment_rc=False,
        augment_shift=0,
        augment_crop=True,
    )
    np.random.seed(0)
    starts = set()
    for _ in range(80):
        item = ds_jitter[0]
        first_bin = int(item.coverage_targets[0, 0].item())
        starts.add(first_bin)
        expected_bins = np.arange(
            first_bin, first_bin + ds_jitter.target_length, dtype=np.float16
        )
        np.testing.assert_array_equal(item.coverage_targets[0].numpy(), expected_bins)
        assert int(item.sequence[:, 0].argmax().item()) == first_bin % 4
        expected_gene_pos = (margin_bins + 3) - first_bin
        assert item.gene_out_mask[0, expected_gene_pos].item() is True
    assert starts == set(range(0, 2 * margin_bins + 1))


def test_seq_dataset_jitter_bounds_with_extra_target_crop(tmp_path):
    """When extra_crop_bins > extra_crop_bp // pool_width (e.g. Cropping1D), jitter stays within sequence margin."""
    # Stored 48 bp (12 bins), sequence crop 8 bp (2 bins) -> model input 32 bp,
    # target crop 4 bins (2 seq margin + 2 internal model crop) -> 4 target bins.
    _write_synthetic_dataset(tmp_path, stored_seq_len=48, pool_width=4)
    ds = SeqDataset(
        str(tmp_path),
        split_label="fold0",
        mode="train",
        extra_crop_bp=8,
        extra_crop_bins=4,
        augment_rc=False,
        augment_shift=0,
        augment_crop=True,
    )
    assert ds.seq_length == 32
    assert ds.target_length == 4
    np.random.seed(1)
    bin_starts = set()
    for _ in range(80):
        item = ds[0]
        assert item.sequence.shape == (4, 32)
        first_tgt_bin = int(item.coverage_targets[0, 0].item())
        bin_starts.add(first_tgt_bin)
        # First sequence bin sits 2 bins left of first target bin (internal 2-bin crop)
        first_seq_bin = first_tgt_bin - 2
        assert 0 <= first_seq_bin <= 4
        assert int(item.sequence[:, 0].argmax().item()) == first_seq_bin % 4
    assert bin_starts == {2, 3, 4, 5, 6}


@needs_bedtools
@pytest.mark.parametrize("crop_bp", [0, 512])
def test_wider_dataset_auto_crop_matches_center_slice_and_gene_eval(tmp_path, crop_bp):
    """A wider hound_data -l (L + 2*pad) dataset auto-crops to match a center-cropped copy and aligns GeneCoverage."""
    margin_bp = 128
    pool_width = 32
    seq_len = 16384
    stored_len = seq_len + 2 * margin_bp

    wide_dir = tmp_path / f"wide_c{crop_bp}"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "baskerville.scripts.hound_data",
            "--folds",
            "4",
            "--sample_pct",
            "1.0",
            "-c",
            str(crop_bp),
            "--local",
            "-p",
            "2",
            "-w",
            str(pool_width),
            "--seed",
            "44",
            "--fasta",
            str(DATA_DIR / "sc3.fa.gz"),
            "--targets_cov",
            str(DATA_DIR / "targets_sc3_me.txt"),
            "-l",
            str(stored_len),
            "--stride_train",
            str(seq_len),
            "--stride_test",
            str(seq_len),
            "-o",
            str(wide_dir),
        ],
        check=True,
    )

    ds_wide = SeqDataset(
        str(wide_dir), split_label="fold0", mode="eval", seq_length=seq_len
    )
    assert ds_wide.extra_crop_bp == margin_bp
    assert ds_wide.extra_crop_bins == margin_bp // pool_width
    assert ds_wide.seq_length == seq_len
    assert ds_wide.target_length == (seq_len - 2 * crop_bp) // pool_width
    item_wide = ds_wide[0]
    assert item_wide.sequence.shape == (4, seq_len)
    assert item_wide.coverage_targets.shape[-1] == ds_wide.target_length

    # Build a synthetic unpadded dataset from wide_dir's exact center-cropped BED rows
    # to confirm bit-identical GeneCoverage IDs, sizes, and bin weights.
    seqs_wide = pd.read_csv(
        wide_dir / "sequences.bed", sep="\t", names=["chr", "start", "end", "split"]
    )
    assert (seqs_wide["end"] - seqs_wide["start"] == stored_len - 2 * crop_bp).all()

    center_dir = tmp_path / f"center_c{crop_bp}"
    center_dir.mkdir()
    stats = json.loads((wide_dir / "statistics.json").read_text())
    stats["seq_length"] = seq_len
    stats["target_length"] = (seq_len - 2 * crop_bp) // pool_width
    (center_dir / "statistics.json").write_text(json.dumps(stats))
    shutil.copy(wide_dir / "targets.txt", center_dir / "targets.txt")
    seqs_center = seqs_wide.copy()
    seqs_center["start"] += margin_bp
    seqs_center["end"] -= margin_bp
    seqs_center.to_csv(
        center_dir / "sequences.bed", sep="\t", header=False, index=False
    )
    (center_dir / "examples").mkdir()
    z_in = zarr.open_group(wide_dir / "examples" / "fold0.zarr", mode="r")
    z_out = zarr.open_group(center_dir / "examples" / "fold0.zarr", mode="w")
    mb = margin_bp // pool_width
    z_out.create_array("sequence", data=z_in["sequence"][:, margin_bp:-margin_bp])
    z_out.create_array("target", data=z_in["target"][:, :, mb:-mb])

    ds_center = SeqDataset(
        str(center_dir), split_label="fold0", mode="eval", seq_length=seq_len
    )
    assert ds_center.extra_crop_bp is None
    assert torch.equal(ds_wide[0].sequence, ds_center[0].sequence)
    assert torch.equal(ds_wide[0].coverage_targets, ds_center[0].coverage_targets)

    meta = ds_wide.targets_df.copy()
    meta["gene"] = 1
    model = SimpleNamespace(
        output_crop_bp=lambda: crop_bp,
        model=SimpleNamespace(output_stride=pool_width),
        untransform_fn=untransform_preds,
    )
    gene_out = tmp_path / f"gene_out_c{crop_bp}"
    gene_out.mkdir()
    args = SimpleNamespace(
        out_dir=gene_out,
        genes_gtf=str(DATA_DIR / "sc3_genes.gtf"),
        span=False,
        pseudo_qtl=0.5,
        seq_step=1,
    )
    scorer_wide = GeneCoverage(ds_wide, model, meta, args)
    scorer_center = GeneCoverage(ds_center, model, meta, args)
    assert scorer_wide.ids == scorer_center.ids
    assert np.array_equal(scorer_wide.sizes, scorer_center.sizes)
    for row in scorer_center.overlaps:
        w_parts = scorer_wide.overlaps[row]
        c_parts = scorer_center.overlaps[row]
        assert len(w_parts) == len(c_parts)
        for wp, cp in zip(w_parts, c_parts):
            assert wp[:2] == cp[:2]
            np.testing.assert_array_equal(wp[2], cp[2])
            np.testing.assert_allclose(wp[3], cp[3])


def test_seq_dataset_crop_validation_guards(tmp_path):
    """SeqDataset rejects invalid seq_length, divisibility, negative/non-positive crops, and jitter mismatches."""
    _write_synthetic_dataset(tmp_path, stored_seq_len=32, pool_width=4)

    with pytest.raises(ValueError, match="non-negative"):
        SeqDataset(str(tmp_path), split_label="fold0", mode="train", augment_shift=-1)
    with pytest.raises(ValueError, match="positive"):
        SeqDataset(str(tmp_path), split_label="fold0", mode="eval", seq_length=0)
    with pytest.raises(ValueError, match="exceeds"):
        SeqDataset(str(tmp_path), split_label="fold0", mode="eval", seq_length=40)
    with pytest.raises(ValueError, match="even"):
        SeqDataset(str(tmp_path), split_label="fold0", mode="eval", seq_length=31)
    with pytest.raises(ValueError, match="divisible"):
        SeqDataset(str(tmp_path), split_label="fold0", mode="eval", seq_length=28)
    # Pre-cropped targets (crop_bp > 0) allow explicit extra_crop_bins=0 under auto-crop
    # when jitter is disabled; enabling augment_crop still enforces the minimum target crop.
    precrop_dir = tmp_path / "precrop"
    precrop_dir.mkdir()
    _write_synthetic_dataset(precrop_dir, stored_seq_len=48, crop_bp=8, pool_width=4)
    ds_auto_precrop = SeqDataset(
        str(precrop_dir),
        split_label="fold0",
        mode="eval",
        seq_length=32,
        extra_crop_bins=0,
    )
    ds_exp_precrop = SeqDataset(
        str(precrop_dir),
        split_label="fold0",
        mode="eval",
        extra_crop_bp=8,
        extra_crop_bins=0,
    )
    assert ds_auto_precrop.extra_crop_bp == 8
    assert ds_auto_precrop.extra_crop_bins == 0
    assert ds_auto_precrop.target_length == 8
    assert torch.equal(
        ds_auto_precrop[0].coverage_targets, ds_exp_precrop[0].coverage_targets
    )
    with pytest.raises(ValueError, match="extra_crop_bins"):
        SeqDataset(
            str(precrop_dir),
            split_label="fold0",
            mode="train",
            seq_length=32,
            extra_crop_bins=0,
            augment_crop=True,
        )
    # Auto-crop with explicit extra_crop_bins >= auto_crop_bp // pool_width (e.g. Cropping1D) succeeds
    ds_autocrop_extra = SeqDataset(
        str(tmp_path),
        split_label="fold0",
        mode="eval",
        seq_length=16,
        extra_crop_bins=3,
    )
    assert ds_autocrop_extra.extra_crop_bp == 8
    assert ds_autocrop_extra.extra_crop_bins == 3
    assert ds_autocrop_extra.target_length == 2
    with pytest.raises(ValueError, match="non-negative"):
        SeqDataset(str(tmp_path), split_label="fold0", mode="eval", extra_crop_bp=-4)
    with pytest.raises(ValueError, match="non-negative"):
        SeqDataset(str(tmp_path), split_label="fold0", mode="eval", extra_crop_bins=-1)
    with pytest.raises(ValueError, match="seq_length"):
        SeqDataset(str(tmp_path), split_label="fold0", mode="eval", extra_crop_bp=16)
    with pytest.raises(ValueError, match="target_length"):
        SeqDataset(str(tmp_path), split_label="fold0", mode="eval", extra_crop_bins=4)
    # Explicit extra_crop_bp takes precedence over seq_length (e.g. cropping a matching dataset)
    ds_explicit = SeqDataset(
        str(tmp_path),
        split_label="fold0",
        mode="eval",
        seq_length=32,
        extra_crop_bp=4,
        extra_crop_bins=1,
    )
    assert ds_explicit.seq_length == 24
    assert ds_explicit.target_length == 6
    # Explicit extra_crop_bp=0 suppresses seq_length auto-cropping
    ds_zero_override = SeqDataset(
        str(tmp_path),
        split_label="fold0",
        mode="eval",
        seq_length=16,
        extra_crop_bp=0,
        extra_crop_bins=0,
    )
    assert ds_zero_override.extra_crop_bp == 0
    assert ds_zero_override.extra_crop_bins == 0
    assert ds_zero_override.seq_length == 32
    assert ds_zero_override.target_length == 8
    with pytest.raises(ValueError, match="divisible"):
        SeqDataset(
            str(tmp_path),
            split_label="fold0",
            mode="train",
            extra_crop_bp=2,
            extra_crop_bins=1,
            augment_crop=True,
        )
    with pytest.raises(ValueError, match="extra_crop_bins"):
        SeqDataset(
            str(tmp_path),
            split_label="fold0",
            mode="train",
            extra_crop_bp=8,
            extra_crop_bins=1,
            augment_crop=True,
        )


def test_seq_dataset_data_crop_bp_and_cropping1d_alignment(tmp_path):
    """Wider dataset with stored data_crop_bp > 0 and Cropping1D extra_crop_bins stays base-pair aligned."""
    # Stored DNA: 64 bp (bins 0..15, pool_width=4); data_crop_bp=8 (2 bins/side) ->
    # stored targets cover genomic bins 2..13 (12 bins, target values 0..11).
    # Model seq_length=48 -> auto_crop_bp=8 (2 bins/side); extra_crop_bins=3 adds
    # 1 extra internal model crop bin/side -> target_length=6.
    # For genomic seq start s_bin = 2 - shift_bin (shift_bin in [-2, 2]):
    #   model input covers genomic bins [s_bin, s_bin + 12)
    #   after data_crop_bp (2 bins) + extra internal crop (1 bin) = 3 bins/side,
    #   predicted targets cover genomic bins [s_bin + 3, s_bin + 9), which equals
    #   stored target bins [s_bin + 1, s_bin + 7) = [3 - shift_bin, 9 - shift_bin).
    _write_synthetic_dataset(tmp_path, stored_seq_len=64, pool_width=4, crop_bp=8)

    ds_eval = SeqDataset(
        str(tmp_path),
        split_label="fold0",
        mode="eval",
        seq_length=48,
        extra_crop_bins=3,
    )
    assert ds_eval.seq_length == 48
    assert ds_eval.extra_crop_bp == 8
    assert ds_eval.extra_crop_bins == 3
    assert ds_eval.target_length == 6
    item_eval = ds_eval[0]
    assert int(item_eval.sequence[:, 0].argmax().item()) == 2 % 4
    np.testing.assert_array_equal(
        item_eval.coverage_targets[0].numpy(), np.arange(3, 9, dtype=np.float16)
    )

    ds_train = SeqDataset(
        str(tmp_path),
        split_label="fold0",
        mode="train",
        seq_length=48,
        extra_crop_bins=3,
        augment_rc=False,
        augment_shift=0,
        augment_crop=True,
    )
    np.random.seed(11)
    seen_shifts = set()
    for _ in range(80):
        item = ds_train[0]
        first_tgt_bin = int(item.coverage_targets[0, 0].item())
        shift_bin = 3 - first_tgt_bin
        seen_shifts.add(shift_bin)
        expected_seq_bin = 2 - shift_bin
        assert int(item.sequence[:, 0].argmax().item()) == expected_seq_bin % 4
        np.testing.assert_array_equal(
            item.coverage_targets[0].numpy(),
            np.arange(first_tgt_bin, first_tgt_bin + 6, dtype=np.float16),
        )
    assert seen_shifts == {-2, -1, 0, 1, 2}


def test_seq_dataset_gene_only_checks_empty_genes_after_crop(tmp_path):
    """Gene-only auto-crop preserves interior genes and rejects sequences whose exons lie solely in cropped flanks."""
    # Valid interior gene survives auto-crop and slices gene_out_mask accurately
    interior_dir = tmp_path / "interior"
    interior_dir.mkdir()
    _write_synthetic_dataset(
        interior_dir,
        stored_seq_len=32,
        pool_width=4,
        num_targets=0,
        include_genes=True,
        gene_bin=4,
    )
    ds_ok = SeqDataset(
        str(interior_dir), split_label="fold0", mode="eval", seq_length=16
    )
    item_ok = ds_ok[0]
    assert item_ok.sequence.shape == (4, 16)
    assert item_ok.gene_out_mask.shape == (1, 4)
    assert item_ok.gene_out_mask[0, 2].item() is True
    assert item_ok.gene_presence[0].item() is True

    # Flank-only gene raises ValueError after cropping
    flank_dir = tmp_path / "flank"
    flank_dir.mkdir()
    _write_synthetic_dataset(
        flank_dir,
        stored_seq_len=32,
        pool_width=4,
        num_targets=0,
        include_genes=True,
        gene_bin=0,
    )

    # Auto-cropped via seq_length (center crop [2:6] removes bin 0)
    ds_auto = SeqDataset(
        str(flank_dir), split_label="fold0", mode="eval", seq_length=16
    )
    with pytest.raises(ValueError, match="Sequence 0 has no valid genes"):
        _ = ds_auto[0]

    # Explicit extra_crop_bins (center crop [1:7] removes bin 0)
    ds_extra = SeqDataset(
        str(flank_dir), split_label="fold0", mode="eval", extra_crop_bins=1
    )
    with pytest.raises(ValueError, match="Sequence 0 has no valid genes"):
        _ = ds_extra[0]


def test_seq_dataset_gene_only_jitter_samples_valid_crops(tmp_path):
    """Gene-only crop jitter samples only crops retaining an active gene; raises if none exist."""
    # 8 stored bins, 4 model bins, single gene at bin 2 -> valid starts [0, 1, 2]
    # place the gene at local bins {2, 1, 0}; starts [3, 4] are empty and skipped.
    valid_dir = tmp_path / "valid_jitter"
    valid_dir.mkdir()
    _write_synthetic_dataset(
        valid_dir,
        stored_seq_len=32,
        pool_width=4,
        num_targets=0,
        include_genes=True,
        gene_bin=2,
    )
    ds_jitter = SeqDataset(
        str(valid_dir),
        split_label="fold0",
        mode="train",
        seq_length=16,
        augment_rc=False,
        augment_shift=0,
        augment_crop=True,
    )
    np.random.seed(0)
    gene_positions = set()
    for _ in range(40):
        item = ds_jitter[0]
        assert item.gene_presence.any().item() is True
        pos = torch.nonzero(item.gene_out_mask[0], as_tuple=False).flatten().tolist()
        assert len(pos) == 1
        gene_positions.add(pos[0])
    assert gene_positions == {0, 1, 2}

    # No candidate crop covers bin 0 (extra_crop_bp=4 -> max_shift_bin=1,
    # extra_crop_bins=3 -> candidate starts [2, 3, 4] all miss bin 0).
    empty_dir = tmp_path / "empty_jitter"
    empty_dir.mkdir()
    _write_synthetic_dataset(
        empty_dir,
        stored_seq_len=48,
        pool_width=4,
        num_targets=0,
        include_genes=True,
        gene_bin=0,
    )
    ds_empty = SeqDataset(
        str(empty_dir),
        split_label="fold0",
        mode="train",
        extra_crop_bp=4,
        extra_crop_bins=3,
        augment_rc=False,
        augment_shift=0,
        augment_crop=True,
    )
    with pytest.raises(ValueError, match="Sequence 0 has no valid genes"):
        _ = ds_empty[0]


def test_scripts_forward_seq_length_and_train_augment_flags(tmp_path, monkeypatch):
    """hound_train, hound_eval, and hound_qmap_calibrate forward seq_length; hound_train reads augment_* from train."""
    from baskerville.scripts import hound_eval, hound_qmap_calibrate, hound_train

    # 1. hound_train: reads augment_* from params['train'] (augment_crop defaults False) and forwards seq_length
    params = {
        "train": {
            "augment_rc": False,
            "augment_shift": 3,
        },
        "model": {
            "seq_length": 786432,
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

    seen_train = []

    class _FakeDataset:
        def __init__(self, *args, **kwargs):
            seen_train.append(kwargs)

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
    train_kwargs = [kw for kw in seen_train if kw.get("mode") == "train"]
    eval_kwargs = [kw for kw in seen_train if kw.get("mode") == "eval"]
    assert len(train_kwargs) == 1 and len(eval_kwargs) == 1
    assert train_kwargs[0]["seq_length"] == 786432
    assert eval_kwargs[0]["seq_length"] == 786432
    assert train_kwargs[0]["augment_rc"] is False
    assert train_kwargs[0]["augment_shift"] == 3
    assert train_kwargs[0]["augment_crop"] is False

    # 2. hound_eval: forwards seq_length=params['model'].get('seq_length')
    seen_eval = []

    class _StopEval(Exception):
        pass

    def _capture_eval_ds(*args, **kwargs):
        seen_eval.append(kwargs)
        raise _StopEval()

    monkeypatch.setattr(hound_eval.dataset, "SeqDataset", _capture_eval_ds)
    with pytest.raises(_StopEval):
        hound_eval.main(
            [
                "-o",
                str(tmp_path / "eval_out"),
                str(params_file),
                str(tmp_path / "model.pth"),
                str(data_dir),
            ]
        )
    assert len(seen_eval) == 1
    assert seen_eval[0]["seq_length"] == 786432

    # 3. hound_qmap_calibrate: forwards seq_length=params['model'].get('seq_length')
    seen_qmap = []

    class _FakeModel:
        def __init__(self, *a, **kw):
            self.model = SimpleNamespace(
                to=lambda d: SimpleNamespace(eval=lambda: None)
            )

        def restore(self, *a, **kw):
            pass

    def _capture_qmap_ds(*args, **kwargs):
        seen_qmap.append(kwargs)
        raise _StopEval()

    monkeypatch.setattr(hound_qmap_calibrate.seqnn, "SeqNN", _FakeModel)
    monkeypatch.setattr(
        hound_qmap_calibrate.dataset, "discover_num_folds", lambda _: None
    )
    monkeypatch.setattr(hound_qmap_calibrate.dataset, "SeqDataset", _capture_qmap_ds)
    with pytest.raises(_StopEval):
        hound_qmap_calibrate.main(
            [str(params_file), str(tmp_path / "model.pth"), str(data_dir)]
        )
    assert len(seen_qmap) == 1
    assert seen_qmap[0]["seq_length"] == 786432


def test_legacy_pad_bp_raises(tmp_path):
    """Un-migrated datasets with nonzero pad_bp in statistics.json fail fast."""
    _write_synthetic_dataset(tmp_path, stored_seq_len=48, pool_width=4)
    stats_path = tmp_path / "statistics.json"
    stats = json.loads(stats_path.read_text())

    stats["pad_bp"] = 8
    stats_path.write_text(json.dumps(stats))
    with pytest.raises(ValueError, match="Legacy 'pad_bp'"):
        SeqDataset(str(tmp_path), "fold0", mode="eval", seq_length=32)

    stats["pad_bp"] = 0
    stats_path.write_text(json.dumps(stats))
    ds = SeqDataset(str(tmp_path), "fold0", mode="eval", seq_length=32)
    assert ds.seq_length == 32
    assert ds.extra_crop_bp == 8


def test_mastiff_arch_wider_dataset_train_and_eval(tmp_path):
    """Mastiff-style multi-species model trains with augment_crop=True and evaluates on wider Zarr datasets."""
    from baskerville.scripts import hound_eval, hound_train

    stored_len = 256
    model_len = 192
    pool_width = 16
    stored_bins = stored_len // pool_width

    rng = np.random.default_rng(7)
    data_dirs = []
    for sp, n_targets in (("hg38", 3), ("mm10", 2)):
        root = tmp_path / sp
        (root / "examples").mkdir(parents=True)
        (root / "statistics.json").write_text(
            json.dumps(
                {
                    "seq_length": stored_len,
                    "target_length": stored_bins,
                    "num_targets": n_targets,
                    "pool_width": pool_width,
                    "crop_bp": 0,
                    "fold0_seqs": 2,
                    "fold1_seqs": 2,
                    "fold2_seqs": 2,
                }
            )
        )
        pd.DataFrame(
            {
                "identifier": [f"{sp}_t{i}" for i in range(n_targets)],
                "strand_pair": list(range(n_targets)),
                "description": [f"RNA:{sp}_t{i}" for i in range(n_targets)],
            }
        ).to_csv(root / "targets.txt", sep="\t")
        for fi in range(3):
            z = zarr.open_group(root / "examples" / f"fold{fi}.zarr", mode="w")
            z.create_array(
                "sequence",
                data=rng.integers(0, 4, size=(2, stored_len), dtype=np.uint8),
            )
            z.create_array(
                "target",
                data=rng.uniform(0.1, 2.0, size=(2, n_targets, stored_bins)).astype(
                    np.float16
                ),
            )
        data_dirs.append(root)

    params = {
        "train": {
            "batch_size": 2,
            "augment_rc": True,
            "augment_shift": 1,
            "augment_crop": True,
            "optimizer": "adamw",
            "learning_rate": 1e-3,
            "train_epochs_max": 1,
            "loss": "poisson_mn",
            "mix_dtype": "bfloat16",
            "num_workers": 0,
            "num_eval_workers": 0,
            "pin_mem": False,
        },
        "model": {
            "seq_length": model_len,
            "trunk": [
                {
                    "name": "ConvDNA",
                    "in_channels": 4,
                    "out_channels": 16,
                    "kernel_size": 5,
                    "pool_size": 2,
                },
                {
                    "name": "ConvTower",
                    "in_channels": 16,
                    "out_channels": 32,
                    "kernel_size": 3,
                    "divisible_by": 8,
                    "act_func": "silu",
                    "norm_type": "batch_sp_v2",
                    "pool_size": 2,
                    "repeat": 4,
                    "num_species": 2,
                    "residual_pad": True,
                    "conv_bias": True,
                },
                {
                    "name": "HydraTower",
                    "channels": 32,
                    "expand": 2,
                    "d_state": 4,
                    "headdim": 16,
                    "dropout": 0.0,
                    "repeat": 1,
                },
                {
                    "name": "UnetTower",
                    "channels": 32,
                    "unet_channels": [32],
                    "act_func": "silu",
                    "norm_type": "batch_sp_v2",
                    "repeat": 1,
                    "num_species": 2,
                },
            ],
            "head_0_human": {
                "name": "Final",
                "in_channels": 32,
                "num_targets": 3,
                "act_func": "silu",
            },
            "head_1_mouse": {
                "name": "Final",
                "in_channels": 32,
                "num_targets": 2,
                "act_func": "silu",
            },
        },
    }
    params_file = tmp_path / "params_mastiff_mini.json"
    params_file.write_text(json.dumps(params))

    train_dir = tmp_path / "train_out"
    hound_train.main(
        [
            "--fold",
            "0",
            "-o",
            str(train_dir),
            str(params_file),
            str(data_dirs[0]),
            str(data_dirs[1]),
        ]
    )
    assert (train_dir / "model_best.pth").is_file()

    eval_dir = tmp_path / "eval_out"
    hound_eval.main(
        [
            "--head",
            "0",
            "--split",
            "fold0",
            "--rc",
            "-o",
            str(eval_dir),
            str(params_file),
            str(train_dir / "model_best.pth"),
            str(data_dirs[0]),
        ]
    )
    acc = pd.read_csv(eval_dir / "acc.txt", sep="\t")
    assert len(acc) == 3
    assert np.isfinite(acc["pearsonr"]).all()
