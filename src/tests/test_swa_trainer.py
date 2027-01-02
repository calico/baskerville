"""Tests for Trainer Mastiff controls, hound_swa checkpoint averaging + BN refresh, and train_folds."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import zarr

from baskerville import dataset, seqnn, trainer
from baskerville.scripts import hound_swa, hound_train_folds as htf


def _make_tiny_dataset(
    root: Path, num_seqs: int = 6, seq_len: int = 64, num_targets: int = 2
):
    root.mkdir(parents=True, exist_ok=True)
    pool_width = 4
    target_len = seq_len // pool_width
    (root / "statistics.json").write_text(
        json.dumps(
            {
                "seq_length": seq_len,
                "target_length": target_len,
                "num_targets": num_targets,
                "pool_width": pool_width,
                "crop_bp": 0,
            }
        )
    )
    pd.DataFrame(
        {
            "identifier": [f"t{i}" for i in range(num_targets)],
            "strand_pair": list(range(num_targets)),
            "description": [f"RNA:t{i}" for i in range(num_targets)],
        }
    ).to_csv(root / "targets.txt", sep="\t")
    examples = root / "examples"
    examples.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    for split in ("train", "valid"):
        z = zarr.open_group(examples / f"{split}.zarr", mode="w")
        z.create_array(
            "sequence",
            data=rng.integers(0, 4, size=(num_seqs, seq_len), dtype=np.uint8),
        )
        z.create_array(
            "target",
            data=rng.random(size=(num_seqs, num_targets, target_len)).astype(
                np.float16
            ),
        )


def _tiny_params(num_species: int = 2, **train_overrides):
    train = {
        "batch_size": 2,
        "optimizer": "adamw",
        "learning_rate": 1e-3,
        "warmup_steps": 1,
        "train_epochs_max": 3,
        "loss": "poisson",
        "mix_dtype": "bfloat16",
        "num_workers": 0,
        **train_overrides,
    }
    model = {
        "seq_length": 64,
        "trunk": [
            {
                "name": "ConvDNA",
                "in_channels": 4,
                "out_channels": 8,
                "kernel_size": 3,
                "pool_size": 2,
            },
            {
                "name": "ConvTower",
                "in_channels": 8,
                "out_channels": 8,
                "kernel_size": 3,
                "divisible_by": 4,
                "pool_size": 2,
                "repeat": 1,
                "norm_type": "batch_sp_v2",
                "num_species": num_species,
            },
        ],
    }
    for si in range(num_species):
        model[f"head_{si}_sp{si}"] = {
            "name": "Final",
            "in_channels": 8,
            "num_targets": 2,
        }
    return {"train": train, "model": model}


def test_trainer_eval_batches_max_and_save_best_after_epoch(tmp_path):
    """eval_batches_max caps validation batches; save_best_after_epoch gates model_best{e}.pth."""
    d0 = tmp_path / "d0"
    _make_tiny_dataset(d0, num_seqs=8, num_targets=2)
    params = _tiny_params(
        num_species=1,
        train_epochs_max=3,
        eval_batches_max=1,
        save_best_after_epoch=1,
        save_check_epoch_rate=1,
    )
    train_ds = [dataset.SeqDataset(str(d0), "train", mode="train")]
    eval_ds = [dataset.SeqDataset(str(d0), "valid", mode="eval")]
    out_dir = tmp_path / "train_out"
    out_dir.mkdir()

    tr = trainer.Trainer(params["train"], train_ds, eval_ds, str(out_dir))
    assert tr.eval_batches_max == 1
    assert tr.save_best_after_epoch == 1
    assert tr.save_check_after_epoch == 1

    # Count actual validation batches executed in one _validate_cov call
    model = seqnn.SeqNN(params["model"])
    tr.seqnn_model = model
    tr.model = model.model
    tr._setup_optimization()
    tr._init_metrics()
    tr.log_progress = False
    tr.model.eval()
    with torch.no_grad():
        tr._validate_cov(0)
    # 1 batch of batch_size=2 (out of 8 valid examples) -> 2 examples, 32 bins/track
    assert tr.valid_metrics[0].loss._count == 2
    assert tr.valid_metrics[0].coverage.count == 32

    # Check _save_epoch skips model_best0.pth (ei < save_best_after_epoch) while writing model_best.pth
    tr.saved_best_files = []
    tr.loss_nan = False
    with open(out_dir / "log.txt", "w") as log:
        vb, unimp = tr._save_epoch(0, 0.5, -np.inf, 0, log)
        assert (out_dir / "model_best.pth").exists()
        assert not (out_dir / "model_best0.pth").exists()
        assert not (out_dir / "model_check0.pth").exists()
        vb, unimp = tr._save_epoch(1, 0.6, vb, unimp, log)
        assert (out_dir / "model_best1.pth").exists()
        assert (out_dir / "model_check1.pth").exists()


def test_trainer_compile_raises_recompile_limit_for_multi_dataset(tmp_path):
    """Compiling a multi-dataset trainer raises torch._dynamo.config.recompile_limit."""
    d0, d1 = tmp_path / "d0", tmp_path / "d1"
    _make_tiny_dataset(d0, num_seqs=4)
    _make_tiny_dataset(d1, num_seqs=4)
    params = _tiny_params(num_species=2, compile=True)
    train_ds = [
        dataset.SeqDataset(str(d0), "train", mode="train"),
        dataset.SeqDataset(str(d1), "train", mode="train"),
    ]
    eval_ds = [
        dataset.SeqDataset(str(d0), "valid", mode="eval"),
        dataset.SeqDataset(str(d1), "valid", mode="eval"),
    ]
    out_dir = tmp_path / "train_out"
    out_dir.mkdir()

    old_limit = torch._dynamo.config.recompile_limit
    has_acc = hasattr(torch._dynamo.config, "accumulated_recompile_limit")
    old_acc = torch._dynamo.config.accumulated_recompile_limit if has_acc else None
    try:
        torch._dynamo.config.recompile_limit = 4
        if has_acc:
            torch._dynamo.config.accumulated_recompile_limit = 8
        tr = trainer.Trainer(params["train"], train_ds, eval_ds, str(out_dir))
        model = seqnn.SeqNN(params["model"])
        tr.seqnn_model = model
        tr.model = model.model
        tr._setup_optimization()
        assert torch._dynamo.config.recompile_limit >= 4 * 2 + 4
        if has_acc:
            assert torch._dynamo.config.accumulated_recompile_limit >= 2 * (4 * 2 + 4)
    finally:
        torch._dynamo.config.recompile_limit = old_limit
        if has_acc:
            torch._dynamo.config.accumulated_recompile_limit = old_acc
        torch._dynamo.reset()


def test_hound_swa_averages_float64_strips_orig_mod_and_refreshes_bn(tmp_path):
    """hound_swa selects latest -n checkpoints, averages in float64, validates/remaps via SeqNN, and refreshes BN per dataset with CMA."""
    d0, d1 = tmp_path / "d0", tmp_path / "d1"
    _make_tiny_dataset(d0, num_seqs=4)
    _make_tiny_dataset(d1, num_seqs=8)
    params = _tiny_params(num_species=2)
    params_file = tmp_path / "params.json"
    params_file.write_text(json.dumps(params))

    train_dir = tmp_path / "train"
    train_dir.mkdir()
    base_model = seqnn.SeqNN(params["model"])
    base_sd = {k: v.cpu() for k, v in base_model.model.state_dict().items()}

    # Write 3 numbered checkpoints with _orig_mod. prefix and legacy heads. keys;
    # -n 2 must pick epochs 2 and 10 (numeric sort).
    scales = {1: 10.0, 2: 1.0, 10: 3.0}
    for epoch, scale in scales.items():
        sd = {}
        for k, v in base_sd.items():
            legacy_k = (
                k.replace("heads_cov.", "heads.", 1)
                if k.startswith("heads_cov.")
                else k
            )
            if v.is_floating_point():
                sd[f"_orig_mod.{legacy_k}"] = v.clone() * scale
            else:
                sd[f"_orig_mod.{legacy_k}"] = torch.full_like(v, epoch)
        torch.save(sd, train_dir / f"model_best{epoch}.pth")

    # 1. Pure weight average (no data_dirs) still validates & remaps legacy heads. via SeqNN
    out_avg = tmp_path / "swa_avg.pth"
    hound_swa.main(["-o", str(out_avg), "-n", "2", str(params_file), str(train_dir)])
    avg_sd = torch.load(out_avg, map_location="cpu", weights_only=True)
    assert not any("_orig_mod." in k or k.startswith("heads.") for k in avg_sd)
    assert any(k.startswith("heads_cov.") for k in avg_sd)
    for k, v in base_sd.items():
        if v.is_floating_point():
            torch.testing.assert_close(avg_sd[k], v * 2.0)
        else:
            assert (avg_sd[k] == 10).all()

    # Mismatched params fail strict SeqNN validation even without data_dirs
    bad_params = _tiny_params(num_species=3)
    bad_params_file = tmp_path / "bad_params.json"
    bad_params_file.write_text(json.dumps(bad_params))
    with pytest.raises(RuntimeError):
        hound_swa.main(
            [
                "-o",
                str(tmp_path / "bad.pth"),
                "-n",
                "2",
                str(bad_params_file),
                str(train_dir),
            ]
        )

    # 2. Average + BN refresh over 10 batches per dataset (unequal dataset sizes -> tests cycling & equal species counts)
    out_bn = tmp_path / "swa_bn.pth"
    hound_swa.main(
        [
            "-o",
            str(out_bn),
            "-n",
            "2",
            "-b",
            "10",
            str(params_file),
            str(train_dir),
            str(d0),
            str(d1),
        ]
    )
    bn_sd = torch.load(out_bn, map_location="cpu", weights_only=True)
    # Non-BN weights remain exact float64 average; both species refreshed with exactly 10 batches each
    for k in base_sd:
        if "running_mean" in k or "running_var" in k or "num_batches_tracked" in k:
            assert torch.isfinite(bn_sd[k]).all()
            if "running_mean" in k:
                assert not torch.allclose(bn_sd[k], avg_sd[k])
            if "num_batches_tracked" in k:
                if bn_sd[k].ndim == 1:
                    assert bn_sd[k].tolist() == [10, 10]
                else:
                    assert bn_sd[k].item() == 10
        else:
            torch.testing.assert_close(bn_sd[k], avg_sd[k])


def test_train_folds_transfer_flat_release_layout(tmp_path, monkeypatch):
    """fold_model_relpath resolves flat f{k}c0/model_best.pth and --f_list selects non-contiguous folds."""
    from baskerville.helpers import fold_utils

    release_dir = tmp_path / "models"
    for fi in (0, 13):
        (release_dir / f"f{fi}c0").mkdir(parents=True)
        (release_dir / f"f{fi}c0" / "model_best.pth").write_bytes(b"")
    assert (
        fold_utils.fold_model_relpath(str(release_dir), "f0c0") == "f0c0/model_best.pth"
    )

    train_layout = tmp_path / "train_models"
    (train_layout / "f0c0" / "train").mkdir(parents=True)
    (train_layout / "f0c0" / "train" / "model_best.pth").write_bytes(b"")
    assert (
        fold_utils.fold_model_relpath(str(train_layout), "f0c0")
        == "f0c0/train/model_best.pth"
    )

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    stats = {f"fold{i}_seqs": 1 for i in range(16)}
    (data_dir / "statistics.json").write_text(json.dumps(stats))
    params_file = tmp_path / "params.json"
    params_file.write_text(
        '{\n    "train": {},\n    "model": {\n        "seq_length": 16\n    }\n}\n'
    )
    out_dir = tmp_path / "out_folds"
    monkeypatch.setattr(
        "sys.argv",
        [
            "hound_train_folds",
            "--setup",
            "--f_list",
            "0,13",
            "--transfer",
            str(release_dir),
            "-o",
            str(out_dir),
            str(params_file),
            str(data_dir),
        ],
    )
    htf.main()
    assert sorted(p.name for p in out_dir.iterdir()) == ["f0c0", "f13c0"]
    p13 = json.loads((out_dir / "f13c0" / "params.json").read_text())
    assert p13["model"]["pretrained_model"] == f"{release_dir}/f13c0/model_best.pth"


def test_hound_swa_partial_refresh_preserves_untouched_species_and_honors_model_di(
    tmp_path,
):
    """Partial CMA refresh updates only visited species/heads and restores momentum."""
    d0 = tmp_path / "d0"
    _make_tiny_dataset(d0, num_seqs=4)
    params = _tiny_params(num_species=2, model_di=1)
    params_file = tmp_path / "params.json"
    params_file.write_text(json.dumps(params))

    model = seqnn.SeqNN(params["model"])
    sd = model.model.state_dict()
    for k, v in sd.items():
        if "running_mean" in k:
            sd[k] = torch.full_like(v, 42.0)
        elif "running_var" in k:
            sd[k] = torch.full_like(v, 7.0)
        elif "num_batches_tracked" in k:
            sd[k] = torch.full_like(v, 5)
    ckpt = tmp_path / "model_best0.pth"
    torch.save(sd, ckpt)

    out_bn = tmp_path / "swa_di1.pth"
    hound_swa.main(["-o", str(out_bn), "-b", "2", str(params_file), str(ckpt), str(d0)])
    got = torch.load(out_bn, map_location="cpu", weights_only=True)

    # CondBatchNorm1d: species 0 untouched (42, 7, 5); species 1 replaced by CMA over 2 batches
    mean_k = "trunk.1.layers.0.norm.layer.running_mean"
    var_k = "trunk.1.layers.0.norm.layer.running_var"
    trk_k = "trunk.1.layers.0.norm.layer.num_batches_tracked"
    assert got[trk_k].tolist() == [5, 2]
    assert torch.all(got[mean_k][0] == 42.0)
    assert torch.all(got[var_k][0] == 7.0)
    assert not torch.allclose(got[mean_k][1], torch.full_like(got[mean_k][1], 42.0))
    assert not torch.allclose(got[var_k][1], torch.full_like(got[var_k][1], 7.0))

    # Head 0 updated; head 1 untouched
    assert got["heads_cov.0.0.norm.layer.num_batches_tracked"].item() == 2
    assert got["heads_cov.1.0.norm.layer.num_batches_tracked"].item() == 5
    assert torch.all(got["heads_cov.1.0.norm.layer.running_mean"] == 42.0)
    assert torch.all(got["heads_cov.1.0.norm.layer.running_var"] == 7.0)


def test_train_folds_rejects_invalid_f_list(tmp_path, monkeypatch):
    """--f_list rejects empty strings and out-of-range fold indices."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    stats = {f"fold{i}_seqs": 1 for i in range(4)}
    (data_dir / "statistics.json").write_text(json.dumps(stats))
    params_file = tmp_path / "params.json"
    params_file.write_text(
        '{\n    "train": {},\n    "model": {\n        "seq_length": 16\n    }\n}\n'
    )
    for bad in ("0,99", " , ", "1,1"):
        out_dir = tmp_path / f"out_{bad.strip()}"
        monkeypatch.setattr(
            "sys.argv",
            [
                "hound_train_folds",
                "--setup",
                "--f_list",
                bad,
                "-o",
                str(out_dir),
                str(params_file),
                str(data_dir),
            ],
        )
        with pytest.raises(ValueError, match="f_list"):
            htf.main()


def test_build_bn_loaders_forwards_seq_length_and_augment_crop_default(
    tmp_path, monkeypatch
):
    """build_bn_loaders forwards model seq_length and defaults augment_crop to False when supported."""
    from baskerville.scripts import hound_updatenorm

    seen = []

    class _FakeDataset(torch.utils.data.Dataset):
        def __init__(
            self,
            data_dir,
            split_label="train",
            mode="train",
            extra_crop_bp=None,
            extra_crop_bins=None,
            fold=None,
            cross=0,
            seq_length=None,
            augment_rc=True,
            augment_shift=1,
            augment_crop=False,
        ):
            seen.append(
                {
                    "seq_length": seq_length,
                    "augment_rc": augment_rc,
                    "augment_shift": augment_shift,
                    "augment_crop": augment_crop,
                }
            )

        def __len__(self):
            return 2

        def __getitem__(self, idx):
            return idx

    monkeypatch.setattr(hound_updatenorm.dataset, "SeqDataset", _FakeDataset)
    params = {
        "train": {"batch_size": 2, "augment_rc": False, "augment_shift": 2},
        "model": {"seq_length": 786432},
    }
    hound_updatenorm.build_bn_loaders(params, [str(tmp_path)])
    assert seen == [
        {
            "seq_length": 786432,
            "augment_rc": False,
            "augment_shift": 2,
            "augment_crop": False,
        }
    ]


def test_updatenorm_head_minus_one_updates_each_species_bn(tmp_path):
    """With --head -1, each dataset updates its own species CondBatchNorm stats (unless model_di overrides)."""
    from baskerville.scripts import hound_updatenorm

    d0 = tmp_path / "d0"
    d1 = tmp_path / "d1"
    _make_tiny_dataset(d0, num_seqs=4)
    _make_tiny_dataset(d1, num_seqs=4)
    params = _tiny_params(num_species=2)
    loaders = hound_updatenorm.build_bn_loaders(params, [str(d0), str(d1)])
    trk_k = "trunk.1.layers.0.norm.layer.num_batches_tracked"

    snn = seqnn.SeqNN(params["model"])
    hound_updatenorm.update_bn_stats(snn, loaders, model_heads=-1, num_batches=2)
    assert snn.model.state_dict()[trk_k].tolist() == [2, 2]

    snn_override = seqnn.SeqNN(params["model"])
    hound_updatenorm.update_bn_stats(
        snn_override, loaders, model_heads=-1, num_batches=2, model_di=1
    )
    assert snn_override.model.state_dict()[trk_k].tolist() == [0, 4]


def test_hound_swa_ignores_stale_pretrained_model(tmp_path):
    """SWA validates and saves checkpoints even when params['model']['pretrained_model'] does not exist."""
    params = _tiny_params(num_species=1)
    model = seqnn.SeqNN(params["model"])
    ckpt = tmp_path / "model_best0.pth"
    torch.save(model.model.state_dict(), ckpt)

    params["model"]["pretrained_model"] = str(tmp_path / "missing_foundation.pth")
    params_file = tmp_path / "params.json"
    params_file.write_text(json.dumps(params))

    out = tmp_path / "swa.pth"
    hound_swa.main(["-o", str(out), str(params_file), str(ckpt)])
    assert out.is_file()


def test_make_rep_params_handles_compact_json(tmp_path):
    """make_rep_params injects model.pretrained_model regardless of JSON formatting."""
    params_file = tmp_path / "params.json"
    params_file.write_text('{"train":{},"model":{"seq_length":16}}')
    rep_dir = tmp_path / "rep"
    rep_dir.mkdir()
    htf.make_rep_params(str(params_file), str(rep_dir), "/weights/model_best.pth")
    got = json.loads((rep_dir / "params.json").read_text())
    assert got["model"]["pretrained_model"] == "/weights/model_best.pth"
