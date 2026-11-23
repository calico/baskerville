"""Tests for the MPRA head and task="mpra" routing (joint MPRA + genomic models)."""

import copy
import json

import numpy as np
import pytest
import torch

from baskerville.dataset import MultiDataset, MultiSampler, SeqDataset
from baskerville.scripts import hound_data_mpra, hound_export_genomic, hound_train
from baskerville.seqnn import SeqNN

from .conftest import DATA_DIR, make_tvt
from .test_train import epoch_stats

GENOMIC_LEN = 1024
MPRA_LEN = 150

BASE_PARAMS = {
    "seq_length": GENOMIC_LEN,
    "act_func": "gelu",
    "norm_type": "batch",
    "trunk": [
        {"name": "ConvDNA", "in_channels": 4, "out_channels": 16, "kernel_size": 7},
        {
            "name": "ConvTower",
            "in_channels": 16,
            "out_channels": 32,
            "divisible_by": 8,
            "kernel_size": 5,
            "pool_size": 2,
            "repeat": 3,
            "residual": True,
        },
        {"name": "ConvBlock", "in_channels": 32, "out_channels": 32, "kernel_size": 3},
    ],
    "head": {"name": "Final", "in_channels": 32, "num_targets": 6},
}

MPRA_HEAD = {
    "attach_after": 1,
    "seq_length": MPRA_LEN,
    "name": "FinalMPRA",
    "in_channels": 32,
    "conv_channels": [32, 32],
    "num_targets": 1,
}


def make_model(mpra=True, **mpra_overrides):
    params = copy.deepcopy(BASE_PARAMS)
    if mpra:
        params["mpra_head"] = {**MPRA_HEAD, **mpra_overrides}
    model = SeqNN(params)
    model.set_device("cpu")
    model.model.eval()
    return model


def one_hot(batch, length, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, 4, (batch, length), generator=g)
    return torch.nn.functional.one_hot(idx, 4).permute(0, 2, 1).float()


def test_no_mpra_head_is_unchanged():
    """A model without mpra_head has no extra modules and the same parameters."""
    plain = make_model(mpra=False)
    joint = make_model(mpra=True)
    assert plain.model.mpra_head is None
    plain_keys = set(plain.model.state_dict())
    joint_keys = set(joint.model.state_dict())
    assert plain_keys < joint_keys
    assert {k.split(".")[0] for k in joint_keys - plain_keys} == {"mpra_head"}


def test_mpra_forward_shape_and_routing():
    model = make_model()
    out = model.model(one_hot(3, MPRA_LEN), task="mpra")
    assert out.has_mpra and not out.has_coverage
    assert out.mpra.shape == (3, 1, 1)

    out = model.model(one_hot(2, GENOMIC_LEN), task="genomic")
    assert out.has_coverage and not out.has_mpra
    assert out.coverage.shape == (2, 6, GENOMIC_LEN // 8)


def test_mpra_branch_skips_later_blocks():
    """Changing a block after attach_after must not change MPRA predictions."""
    model = make_model()
    x = one_hot(2, MPRA_LEN)
    before = model.model(x, task="mpra").mpra.clone()
    with torch.no_grad():
        for p in model.model.trunk[2].parameters():
            p.add_(1.0)
    after = model.model(x, task="mpra").mpra
    assert torch.equal(before, after)


def test_rc_ensemble_averages_mpra_unflipped():
    model = make_model()
    x = one_hot(4, MPRA_LEN)
    fwd = model.model(x, task="mpra").mpra
    rc = model.model(torch.flip(x, [1, 2]), task="mpra").mpra
    model.ensemble_rc = True
    avg = model(x, task="mpra").mpra
    assert torch.allclose(avg, (fwd + rc) / 2, atol=1e-5)


def test_task_errors():
    with pytest.raises(ValueError, match="requires an mpra_head"):
        make_model(mpra=False).model(one_hot(1, MPRA_LEN), task="mpra")
    with pytest.raises(ValueError, match="Unknown task"):
        make_model().model(one_hot(1, MPRA_LEN), task="protein")
    with pytest.raises(ValueError, match="not a trunk block index"):
        make_model(attach_after=5)


def test_attach_after_length_dependent_block_rejected():
    params = copy.deepcopy(BASE_PARAMS)
    params["trunk"][2] = {
        "name": "TransformerBlock",
        "channels": 32,
        "heads": 2,
        "pos_embed": "rope",
    }
    params["mpra_head"] = {**MPRA_HEAD, "attach_after": 2}
    with pytest.raises(ValueError, match="depends on the input length"):
        SeqNN(params)


def test_trunk_only_restore_skips_mpra_head(tmp_path):
    src = make_model()
    path = tmp_path / "joint.pth"
    torch.save(src.model.state_dict(), path)
    dst = make_model()
    before = {k: v.clone() for k, v in dst.model.mpra_head.state_dict().items()}
    dst.restore(str(path), trunk_only=True)
    for k, v in dst.model.mpra_head.state_dict().items():
        assert torch.equal(v, before[k])


# --- data: per-dataset batch sizes, preloading, MPRA data builder ---


def test_sampler_per_dataset_batch_sizes():
    datasets = [list(range(100)), list(range(30))]
    sampler = MultiSampler(MultiDataset(datasets), batch_size=[16, 4])
    batches = list(sampler)
    assert len(sampler) == len(batches) == 100 // 16 + 30 // 4
    for batch in batches:
        size = 16 if batch[0] < 100 else 4
        assert len(batch) == size
        assert all((i < 100) == (batch[0] < 100) for i in batch)


def test_sampler_scalar_batch_size_unchanged():
    datasets = [list(range(10)), list(range(5))]
    scalar = MultiSampler(MultiDataset(datasets), batch_size=3, mode="test")
    listed = MultiSampler(MultiDataset(datasets), batch_size=[3, 3], mode="test")
    assert list(scalar) == list(listed)


@pytest.fixture
def mpra_data_dir(tmp_path):
    """A small MPRA data directory built with hound_data_mpra."""
    rng = np.random.default_rng(0)
    insert = lambda: "".join(rng.choice(list("ACGT"), 80))  # noqa: E731
    left, right = hound_data_mpra.LEFT_ADAPTER, "GGTTACGGCTGTT"
    table = tmp_path / "mpra.txt"
    with open(table, "w") as out:
        for i in range(200):
            out.write(f"{left}{insert()}{right}\t{rng.uniform(0, 17):.3f}\n")
    data_dir = tmp_path / "mpra_data"
    hound_data_mpra.main([str(table), str(data_dir), "--folds", "4"])
    return table, data_dir


def test_hound_data_mpra_outputs(mpra_data_dir):
    table, data_dir = mpra_data_dir
    stats = json.load(open(data_dir / "statistics.json"))
    assert stats["seq_length"] == MPRA_LEN and stats["num_targets"] == 1
    assert sum(stats[f"fold{i}_seqs"] for i in range(4)) == 200

    # every stored sequence is the LegNet-style 150 bp construct of its input row
    rows = open(table).read().split("\n")
    bed = [
        line.split("\t")
        for line in open(data_dir / "sequences.bed").read().split("\n")[:-1]
    ]
    insert_start = hound_data_mpra.PLASMID.find("N" * 80)
    context = hound_data_mpra.PLASMID[insert_start - MPRA_LEN : insert_start]
    fold0 = SeqDataset(str(data_dir), "fold0", mode="eval")
    fold0_rows = [int(b[1]) for b in bed if b[3] == "fold0"]
    for k in range(5):
        seq, label = rows[fold0_rows[k]].split("\t")
        expected = hound_data_mpra.preprocess_seq(seq, context, MPRA_LEN)
        stored = "".join("ACGT"[i] for i in fold0[k].sequence.argmax(0))
        assert stored == expected
        assert float(fold0[k].coverage_targets) == pytest.approx(float(label), abs=0.01)

    # rebuilding with the same seed gives identical files
    data_dir2 = data_dir.parent / "mpra_data2"
    hound_data_mpra.main([str(table), str(data_dir2), "--folds", "4"])
    assert (
        open(data_dir / "sequences.bed").read()
        == open(data_dir2 / "sequences.bed").read()
    )


@pytest.mark.parametrize("mode", ["eval", "train"])
def test_preload_matches_zarr_reads(mpra_data_dir, mode):
    _, data_dir = mpra_data_dir
    lazy = SeqDataset(str(data_dir), "fold1", mode="eval")
    loaded = SeqDataset(str(data_dir), "fold1", mode=mode, preload_data=True)
    assert len(lazy) == len(loaded)
    if mode == "eval":
        for i in range(len(lazy)):
            assert torch.equal(lazy[i].sequence, loaded[i].sequence)
            assert torch.equal(lazy[i].coverage_targets, loaded[i].coverage_targets)
    else:
        # augmentation must not modify the preloaded arrays
        before = loaded.preloaded["sequence"].copy()
        for _ in range(3):
            for i in range(len(loaded)):
                loaded[i]
        assert np.array_equal(before, loaded.preloaded["sequence"])


# --- trainer: joint MPRA + genomic training ---


def joint_params(**train_overrides):
    """params_sc3 (the repo's small genomic test model) plus an MPRA head."""
    with open(DATA_DIR / "params_sc3.json") as f:
        params = json.load(f)
    train = params["train"]
    train.pop("batch_size")
    train.update(
        {
            "tasks": ["mpra", "genomic"],
            "losses": ["mse", "poisson_mn"],
            "batch_sizes": [32, 16],
            "upsampling_rates": [1, 2],
            "preload_data": [True, False],
            "train_epochs_max": 2,
            "learning_rate": 0.001,
        }
    )
    train.update(train_overrides)
    params["model"]["mpra_head"] = {
        "attach_after": 1,
        "seq_length": MPRA_LEN,
        "name": "FinalMPRA",
        "in_channels": 32,
        "conv_channels": [32],
        "num_targets": 1,
    }
    return params


@pytest.fixture
def mpra_tvt_dir(mpra_data_dir, tmp_path):
    """The MPRA folds as a train/valid/test directory, like the genomic test data."""
    _, folds_dir = mpra_data_dir
    tvt_dir = tmp_path / "mpra_tvt"
    make_tvt(str(folds_dir), str(tvt_dir))
    return str(tvt_dir)


def run_joint(tmp_path, params, mpra_dir, genomic_dir):
    params_file = tmp_path / "params_joint.json"
    with open(params_file, "w") as f:
        json.dump(params, f)
    out_dir = tmp_path / "joint_model"
    hound_train.main(["-o", str(out_dir), str(params_file), mpra_dir, genomic_dir])
    return out_dir, params_file


def test_joint_training_runs(tmp_path, mpra_tvt_dir, data_me_dir, capsys):
    out_dir, params_file = run_joint(
        tmp_path, joint_params(), mpra_tvt_dir, data_me_dir
    )

    # both datasets are trained and validated every epoch, with finite losses
    log = [line.strip() for line in open(out_dir / "log.txt")]
    for di in (0, 1):
        lines = [line for line in log if line.startswith(f"Data {di}")]
        assert len(lines) == 2
        for line in lines:
            stats = epoch_stats(line)
            assert np.isfinite(stats["train_loss"]) and np.isfinite(stats["valid_loss"])

    # the per-dataset table is printed
    table = capsys.readouterr().out
    assert "mpra     mse" in table and "genomic  poisson_mn" in table

    # the saved model reloads strictly with the same params
    params = json.load(open(params_file))
    model = SeqNN(params["model"])
    model.restore(str(out_dir / "model_best.pth"), strict=True)


def test_joint_config_errors(tmp_path, mpra_tvt_dir, data_me_dir):
    with pytest.raises(ValueError, match="needs one entry per dataset"):
        run_joint(tmp_path, joint_params(losses=["mse"]), mpra_tvt_dir, data_me_dir)
    with pytest.raises(ValueError, match="Unknown tasks"):
        params = joint_params(tasks=["protein", "genomic"])
        run_joint(tmp_path, params, mpra_tvt_dir, data_me_dir)

    params = joint_params()
    del params["model"]["mpra_head"]
    with pytest.raises(ValueError, match="no mpra_head"):
        run_joint(tmp_path, params, mpra_tvt_dir, data_me_dir)

    params = joint_params()
    params["model"]["mpra_head"]["seq_length"] = 120
    with pytest.raises(ValueError, match="differs from dataset"):
        run_joint(tmp_path, params, mpra_tvt_dir, data_me_dir)


# --- per-group norms (case6), evaluation, genomic export ---


def norm_group_params(mpra=True):
    """BASE_PARAMS with two BatchNorm groups in the ConvTower (case6-style)."""
    params = copy.deepcopy(BASE_PARAMS)
    params["trunk"][1].update(
        {"norm_type": "batch_sp", "residual_norm_type": "batch_sp", "num_species": 2}
    )
    if mpra:
        params["mpra_head"] = dict(MPRA_HEAD)
    return params


def build(params):
    model = SeqNN(params)
    model.set_device("cpu")
    model.model.eval()
    return model


def randomize_norm_stats(model):
    """Give every BatchNorm distinct running stats, so groups can be told apart."""
    g = torch.Generator().manual_seed(1)
    for module in model.model.modules():
        if isinstance(module, torch.nn.BatchNorm1d):
            module.running_mean.copy_(torch.randn(module.num_features, generator=g))
            module.running_var.copy_(torch.rand(module.num_features, generator=g) + 0.5)


def test_copy_norm_groups(tmp_path):
    single = make_model(mpra=False)
    randomize_norm_stats(single)
    path = tmp_path / "single.pth"
    torch.save(single.model.state_dict(), path)

    grouped = build(norm_group_params(mpra=False))
    with pytest.raises(RuntimeError):
        grouped.restore(str(path), strict=True)
    grouped.restore(str(path), strict=True, copy_norm_groups=True)

    x = one_hot(2, GENOMIC_LEN)
    expected = single.model(x).coverage
    for group in (0, 1):
        assert torch.allclose(grouped.model(x, di=group).coverage, expected, atol=1e-6)


def test_eval_mpra_task_and_norm_group(mpra_data_dir):
    _, data_dir = mpra_data_dir
    data = SeqDataset(str(data_dir), "fold0", mode="eval")
    model = build(norm_group_params())
    randomize_norm_stats(model)

    # task="mpra" scores the MPRA head against the dataset's targets
    results = model.eval(data, batch_size=16, task="mpra", return_values=True)
    preds = torch.tensor(results["coverage"]["preds"][:, 0, 0], dtype=torch.float32)
    targets = torch.tensor(results["coverage"]["targets"][:, 0, 0], dtype=torch.float32)
    r = torch.corrcoef(torch.stack([preds, targets]))[0, 1]
    assert abs(float(results["coverage"]["r"]) - float(r)) < 1e-2

    # di selects the norm group
    r0 = model.eval(data, batch_size=16, task="mpra", di=0)["coverage"]["r"]
    r1 = model.eval(data, batch_size=16, task="mpra", di=1)["coverage"]["r"]
    assert not torch.allclose(torch.as_tensor(r0), torch.as_tensor(r1))


@pytest.mark.parametrize("norm_groups", [False, True])
def test_export_genomic(tmp_path, norm_groups):
    joint = build(norm_group_params() if norm_groups else make_params_dict())
    randomize_norm_stats(joint)
    joint_path, out_path = tmp_path / "joint.pth", tmp_path / "genomic.pth"
    torch.save(joint.model.state_dict(), joint_path)
    genomic_params = tmp_path / "genomic_params.json"
    with open(genomic_params, "w") as f:
        json.dump({"model": BASE_PARAMS}, f)

    argv = [str(joint_path), str(genomic_params), str(out_path)]
    if norm_groups:
        argv += ["--norm_group", "1"]
    hound_export_genomic.main(argv)

    genomic = make_model(mpra=False)
    genomic.restore(str(out_path), strict=True)
    x = one_hot(2, GENOMIC_LEN)
    expected = joint.model(x, di=1 if norm_groups else None).coverage
    assert torch.allclose(genomic.model(x).coverage, expected, atol=1e-6)


def make_params_dict():
    params = copy.deepcopy(BASE_PARAMS)
    params["mpra_head"] = dict(MPRA_HEAD)
    return params


# --- bin head, soft-label KL loss, singleton weights, schedule-free eval prep ---


def test_bin_head_outputs_expected_bin():
    model = make_model(bins=18)
    out = model.model(one_hot(4, MPRA_LEN), task="mpra")
    assert out.mpra.shape == (4, 1, 1) and out.mpra_logprobs.shape == (4, 18)
    probs = out.mpra_logprobs.exp()
    assert torch.allclose(probs.sum(1), torch.ones(4), atol=1e-5)
    assert torch.allclose(
        out.mpra[:, 0, 0], (probs * torch.arange(18)).sum(1), atol=1e-5
    )
    # the RC ensemble still averages the scalar prediction
    model.ensemble_rc = True
    assert model(one_hot(4, MPRA_LEN), task="mpra").mpra.shape == (4, 1, 1)


def test_bin_kl_loss():
    from baskerville.metrics import BinKLLoss

    loss_fn = BinKLLoss(soft_label_sd=0.5)
    y = torch.tensor([3.0, 10.4, 16.9]).reshape(-1, 1, 1)
    # soft labels sum to one and peak in the label's bin
    uniform = torch.full((3, 18), 1 / 18).log()
    assert loss_fn(uniform, y) > 0
    edges = torch.arange(1, 18, dtype=torch.float32)
    cdf = torch.distributions.Normal(y.reshape(-1, 1) + 0.5, 0.5).cdf(edges)
    target = torch.diff(torch.cat([torch.zeros(3, 1), cdf, torch.ones(3, 1)], 1), dim=1)
    assert torch.allclose(target.sum(1), torch.ones(3))
    assert target.argmax(1).tolist() == [3, 10, 17]  # label + 0.5 shift (LegNet)
    assert loss_fn(target.clamp_min(1e-12).log(), y) < 1e-4


def test_singleton_weights():
    from baskerville.metrics import BinKLLoss, MSELoss

    y = torch.tensor([3.0, 10.4]).reshape(-1, 1, 1)
    pred = torch.tensor([4.0, 10.4]).reshape(-1, 1, 1)
    assert torch.isclose(MSELoss()(pred, y), torch.tensor(0.5))
    # singleton (integer label 3.0) weighted 0.3: 0.3 * 1 / (0.3 + 1)
    assert torch.isclose(
        MSELoss(singleton_weight=0.3)(pred, y), torch.tensor(0.3 / 1.3)
    )
    uniform = torch.full((2, 18), 1 / 18).log()
    plain, down = BinKLLoss()(uniform, y), BinKLLoss(singleton_weight=0.0)(uniform, y)
    assert not torch.isclose(plain, down)


@pytest.mark.parametrize(
    "overrides",
    [
        {
            "losses": ["kl_bins", "poisson_mn"],
            "soft_label_sd": 0.5,
            "singleton_soft_label_sd": 1.0,
        },
        {"schedule": "free", "eval_prep_batches": 2},
    ],
)
def test_joint_training_variants(tmp_path, mpra_tvt_dir, data_me_dir, overrides):
    params = joint_params(**overrides)
    if overrides.get("losses", [None])[0] == "kl_bins":
        params["model"]["mpra_head"]["bins"] = 18
    out_dir, params_file = run_joint(tmp_path, params, mpra_tvt_dir, data_me_dir)
    log = [line.strip() for line in open(out_dir / "log.txt")]
    for di in (0, 1):
        for line in [line for line in log if line.startswith(f"Data {di}")]:
            stats = epoch_stats(line)
            assert np.isfinite(stats["train_loss"]) and np.isfinite(stats["valid_loss"])
    model = SeqNN(json.load(open(params_file))["model"])
    model.restore(str(out_dir / "model_best.pth"), strict=True)
