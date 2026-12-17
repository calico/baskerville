"""Numerical parity, determinism, and reproducibility tests for E2 optimizations."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import zarr
from torch.utils.data import DataLoader

from baskerville import blocks, dataset, metrics, seqnn, trainer


def test_stem_conv2d_cl_fp64_parity() -> None:
    torch.manual_seed(0)
    conv_dna = blocks.ConvDNA(
        out_channels=16, kernel_size=13, pool_size=2, act_func="silu"
    ).double()
    conv_tower = blocks.ConvTower(
        in_channels=16,
        out_channels=32,
        kernel_size=5,
        divisible_by=4,
        pool_size=2,
        repeat=3,
        act_func="silu",
        norm_type="batch",
    ).double()
    stem_cl = blocks.StemConv2dCL(
        in_channels=4,
        init_channels=16,
        out_channels=32,
        init_kernel_size=13,
        kernel_size=5,
        divisible_by=4,
        init_pool_size=2,
        pool_size=2,
        repeat=3,
        act_func="silu",
        norm_type="batch",
    ).double()
    stem_cl.copy_weights_from(conv_dna, conv_tower)

    x_ref = torch.randn(2, 4, 256, dtype=torch.float64, requires_grad=True)
    x_cl = x_ref.detach().clone().requires_grad_(True)

    y_ref, _ = conv_tower(conv_dna(x_ref))
    y_cl = stem_cl(x_cl)
    torch.testing.assert_close(y_ref, y_cl, rtol=1e-12, atol=1e-12)

    g = torch.randn_like(y_ref)
    y_ref.backward(g)
    y_cl.backward(g)
    torch.testing.assert_close(x_ref.grad, x_cl.grad, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(
        conv_dna.conv.weight.grad,
        stem_cl.conv_dna.weight.grad.squeeze(2),
        rtol=1e-11,
        atol=1e-11,
    )
    conv_blocks = [m for m in conv_tower.layers if not isinstance(m, torch.nn.MaxPool1d)]
    for i, cb in enumerate(conv_blocks):
        torch.testing.assert_close(
            cb.norm.layer.running_mean, stem_cl.norms[i].running_mean, rtol=1e-12, atol=1e-12
        )
        torch.testing.assert_close(
            cb.norm.layer.running_var, stem_cl.norms[i].running_var, rtol=1e-12, atol=1e-12
        )


def test_final_channels_last_fp64_parity() -> None:
    torch.manual_seed(1)
    f_ref = blocks.Final(in_channels=16, num_targets=12, act_func="silu", norm_type="batch").double()
    f_cl = blocks.Final(
        in_channels=16, num_targets=12, act_func="silu", norm_type="batch", channels_last=True
    ).double()
    f_cl.copy_weights_from(f_ref)

    x_ref = torch.randn(2, 16, 64, dtype=torch.float64, requires_grad=True)
    x_cl = x_ref.detach().clone().requires_grad_(True)

    y_ref = f_ref(x_ref)
    y_cl = f_cl(x_cl)
    torch.testing.assert_close(y_ref, y_cl, rtol=1e-12, atol=1e-12)

    g = torch.randn_like(y_ref)
    y_ref.backward(g)
    y_cl.backward(g)
    torch.testing.assert_close(x_ref.grad, x_cl.grad, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(
        f_ref.conv.weight.grad, f_cl.conv.weight.grad.squeeze(2), rtol=1e-11, atol=1e-11
    )
    torch.testing.assert_close(
        f_ref.norm.layer.running_mean, f_cl.norm.running_mean, rtol=1e-12, atol=1e-12
    )


def test_defer_metric_sync_loss_parity() -> None:
    m_sync = metrics.DatasetMetrics(False, False, None, None, "cpu", defer_sync=False)
    m_async = metrics.DatasetMetrics(False, False, None, None, "cpu", defer_sync=True)
    dummy_yh = type("Out", (), {"has_coverage": False, "has_gene": False})()
    for v in (1.2345, 0.9876, 0.4321):
        t = torch.tensor(v, dtype=torch.float32)
        m_sync.update(dummy_yh, None, None, None, t, 4)
        m_async.update(dummy_yh, None, None, None, t, 4)
    assert m_sync.compute()["loss"] == pytest.approx(m_async.compute()["loss"], rel=1e-12, abs=1e-12)


def _make_tiny_dataset(root: Path, n_seqs: int = 8, seq_len: int = 512, num_targets: int = 4) -> str:
    examples = root / "examples"
    examples.mkdir(parents=True)
    stats = {
        "seq_length": seq_len,
        "target_length": seq_len // 16,
        "num_targets": num_targets,
        "pool_width": 16,
        "seq_depth": 4,
    }
    (root / "statistics.json").write_text(json.dumps(stats))
    rng = np.random.default_rng(42)
    seqs = rng.integers(0, 5, size=(n_seqs, seq_len), dtype=np.uint8)
    targets = rng.random((n_seqs, num_targets, seq_len // 16)).astype(np.float16)
    z = zarr.open(examples / "train.zarr", mode="w")
    z.create_array("sequence", data=seqs)
    z.create_array("target", data=targets)
    pairs = np.arange(num_targets)
    pairs[::2], pairs[1::2] = pairs[1::2].copy(), pairs[::2].copy()
    idents = [f"t{i // 2}{'+' if i % 2 == 0 else '-'}" for i in range(num_targets)]
    descs = [f"DNASE:t{i // 2}" for i in range(num_targets)]
    pd.DataFrame(
        {"identifier": idents, "description": descs, "strand_pair": pairs},
        index=range(num_targets),
    ).to_csv(root / "targets.txt", sep="\t")
    return str(root)


def test_uint8_seq_matches_cpu_1hot_bit_exact() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = _make_tiny_dataset(Path(tmp))
        ds_cpu = dataset.SeqDataset(data_dir, "train", mode="train", uint8_seq=False, seed=123)
        ds_u8 = dataset.SeqDataset(data_dir, "train", mode="train", uint8_seq=True, seed=123)
        bases = torch.arange(4, dtype=torch.uint8).view(1, 4, 1)

        for i in range(len(ds_cpu)):
            b_cpu = ds_cpu[i]
            b_u8 = ds_u8[i]
            assert b_u8.sequence.dtype == torch.uint8
            one_hot = (b_u8.sequence.unsqueeze(0).unsqueeze(1) == bases).to(torch.float16).squeeze(0)
            assert torch.equal(one_hot, b_cpu.sequence)
            assert torch.equal(b_u8.coverage_targets, b_cpu.coverage_targets)


def test_seeded_dataloader_stable_across_num_workers() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = _make_tiny_dataset(Path(tmp), n_seqs=12)
        batches_by_nw = {}
        for nw in (0, 2, 4):
            ds = dataset.SeqDataset(data_dir, "train", mode="train", seed=777)
            multi = dataset.MultiDataset([ds])
            sampler = dataset.MultiSampler(multi, batch_size=3, mode="train", seed=777)
            loader = DataLoader(
                multi,
                batch_sampler=sampler,
                num_workers=nw,
                persistent_workers=(nw > 0),
                collate_fn=trainer.Trainer._collate_multi,
            )
            batches_by_nw[nw] = list(loader)
        for nw in (2, 4):
            assert len(batches_by_nw[nw]) == len(batches_by_nw[0])
            for (_, b0), (_, b1) in zip(batches_by_nw[0], batches_by_nw[nw]):
                assert torch.equal(b0.sequence, b1.sequence)
                assert torch.equal(b0.coverage_targets, b1.coverage_targets)


def test_seeded_dataloader_multi_epoch_persistent_workers() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = _make_tiny_dataset(Path(tmp), n_seqs=12)
        epochs_by_nw = {}
        for nw in (0, 2):
            ds = dataset.SeqDataset(data_dir, "train", mode="train", seed=777)
            multi = dataset.MultiDataset([ds])
            sampler = dataset.MultiSampler(multi, batch_size=3, mode="train", seed=777)
            loader = DataLoader(
                multi,
                batch_sampler=sampler,
                num_workers=nw,
                persistent_workers=(nw > 0),
                collate_fn=trainer.Trainer._collate_multi,
            )
            ep_batches = {}
            for ep in (0, 1):
                sampler.set_epoch(ep)
                ep_batches[ep] = list(loader)
            epochs_by_nw[nw] = ep_batches

        for ep in (0, 1):
            for (_, b0), (_, b1) in zip(epochs_by_nw[0][ep], epochs_by_nw[2][ep]):
                assert torch.equal(b0.sequence, b1.sequence)
                assert torch.equal(b0.coverage_targets, b1.coverage_targets)
        assert any(
            not torch.equal(b0.sequence, b1.sequence)
            for (_, b0), (_, b1) in zip(epochs_by_nw[0][0], epochs_by_nw[0][1])
        )


def test_end_to_end_trainer_step_parity() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        data_dir = _make_tiny_dataset(tmp_path / "data", n_seqs=8, seq_len=512, num_targets=4)
        base_model = {
            "seq_length": 512,
            "act_func": "silu",
            "trunk": [
                {"name": "ConvDNA", "out_channels": 16, "kernel_size": 7, "pool_size": 2},
                {
                    "name": "ConvTower",
                    "in_channels": 16,
                    "out_channels": 32,
                    "kernel_size": 5,
                    "divisible_by": 4,
                    "pool_size": 2,
                    "repeat": 3,
                },
            ],
            "head_human": {"name": "Final", "in_channels": 32, "num_targets": 4},
        }
        opt_model = {
            "seq_length": 512,
            "act_func": "silu",
            "trunk": [
                {
                    "name": "StemConv2dCL",
                    "in_channels": 4,
                    "init_channels": 16,
                    "out_channels": 32,
                    "init_kernel_size": 7,
                    "kernel_size": 5,
                    "divisible_by": 4,
                    "init_pool_size": 2,
                    "pool_size": 2,
                    "repeat": 3,
                }
            ],
            "head_human": {"name": "Final", "in_channels": 32, "num_targets": 4, "channels_last": True},
        }
        m_ref = seqnn.SeqNN(base_model).model
        m_opt = seqnn.SeqNN(opt_model).model
        m_opt.trunk[0].copy_weights_from(m_ref.trunk[0], m_ref.trunk[1])
        m_opt.heads_cov[0][0].copy_weights_from(m_ref.heads_cov[0][0])

        train_cfg_ref = {
            "batch_size": 4,
            "optimizer": "adamw",
            "schedule": "cosine",
            "learning_rate": 1e-3,
            "warmup_steps": 1,
            "train_epochs_max": 2,
            "loss": "poisson_mn",
            "mix_dtype": "bfloat16",
            "seed": 99,
            "num_workers": 0,
        }
        train_cfg_opt = {
            **train_cfg_ref,
            "uint8_seq": True,
            "defer_metric_sync": True,
            "keep_y_fp16": True,
        }

        tr_ref = trainer.Trainer(
            train_cfg_ref,
            [dataset.SeqDataset(data_dir, "train", mode="train", seed=99)],
            [],
            str(tmp_path / "ref"),
        )
        tr_ref.model = m_ref
        tr_ref._setup_optimization()
        tr_ref._init_metrics()
        tr_ref.model.train()

        tr_opt = trainer.Trainer(
            train_cfg_opt,
            [dataset.SeqDataset(data_dir, "train", mode="train", uint8_seq=True, seed=99)],
            [],
            str(tmp_path / "opt"),
        )
        tr_opt.model = m_opt
        tr_opt._setup_optimization()
        tr_opt._init_metrics()
        tr_opt.model.train()

        losses_ref, losses_opt = [], []
        for (di_r, b_r), (di_o, b_o) in zip(tr_ref.train_dataload, tr_opt.train_dataload):
            tr_ref.optimizer.zero_grad()
            l_r = tr_ref._train_batch_cov(di_r, b_r, score=False)
            tr_ref._optimizer_step(l_r)
            losses_ref.append(l_r.item())

            tr_opt.optimizer.zero_grad()
            l_o = tr_opt._train_batch_cov(di_o, b_o, score=False)
            tr_opt._optimizer_step(l_o)
            losses_opt.append(l_o.item())

        torch.testing.assert_close(
            torch.tensor(losses_ref), torch.tensor(losses_opt), rtol=1e-5, atol=1e-5
        )
        assert tr_ref.train_metrics[0].compute()["loss"] == pytest.approx(
            tr_opt.train_metrics[0].compute()["loss"], rel=1e-5, abs=1e-5
        )


def test_keep_y_fp16_loss_parity() -> None:
    torch.manual_seed(7)
    y_pred = torch.rand(2, 4, 32, dtype=torch.float32) + 0.1
    y_fp16 = (torch.rand(2, 4, 32) * 5.0).to(torch.float16)
    y_fp32 = y_fp16.float()

    for loss_fn in (
        metrics.PoissonLoss(),
        metrics.PoissonMultinomialLoss(weight_range=10, weight_exp=4),
        metrics.PoissonTreeLoss(split_knee=8, split_step=0.085, weight_range=10, weight_exp=8),
    ):
        l16 = loss_fn(y_pred, y_fp16)
        l32 = loss_fn(y_pred, y_fp32)
        torch.testing.assert_close(l16, l32, rtol=1e-6, atol=1e-6)


def test_cuda_batch_prefetcher_parity(tmp_path) -> None:
    """CudaBatchPrefetcher preserves exact batch tensors and training loss trajectory."""
    data_dir = _make_tiny_dataset(tmp_path / "data", n_seqs=8, seq_len=512, num_targets=4)
    cfg = {
        "batch_size": 2,
        "optimizer": "adamw",
        "schedule": "cosine",
        "learning_rate": 1e-3,
        "warmup_steps": 1,
        "train_epochs_max": 1,
        "loss": "poisson",
        "mix_dtype": "bfloat16",
        "uint8_seq": True,
        "keep_y_fp16": True,
        "defer_metric_sync": True,
        "seed": 17,
        "num_workers": 0,
    }
    model_cfg = {
        "seq_length": 512,
        "augment_rc": False,
        "trunk": [
            {"name": "ConvDNA", "in_channels": 4, "out_channels": 16, "kernel_size": 5, "pool_size": 2},
            {"name": "ConvTower", "in_channels": 16, "out_channels": 32, "kernel_size": 3, "pool_size": 2, "repeat": 3},
        ],
        "head_human": {"name": "Final", "in_channels": 32, "num_targets": 4},
    }
    m_ref = seqnn.SeqNN(model_cfg).model
    m_pre = seqnn.SeqNN(model_cfg).model
    m_pre.load_state_dict(m_ref.state_dict())

    tr_ref = trainer.Trainer(
        cfg,
        [dataset.SeqDataset(data_dir, "train", mode="train", uint8_seq=True, seed=17)],
        [],
        str(tmp_path / "ref"),
    )
    tr_ref.model = m_ref.to(tr_ref.device)
    tr_ref._setup_optimization()
    tr_ref._init_metrics()
    tr_ref.model.train()

    tr_pre = trainer.Trainer(
        {**cfg, "async_h2d": True},
        [dataset.SeqDataset(data_dir, "train", mode="train", uint8_seq=True, seed=17)],
        [],
        str(tmp_path / "pre"),
    )
    tr_pre.model = m_pre.to(tr_pre.device)
    tr_pre._setup_optimization()
    tr_pre._init_metrics()
    tr_pre.model.train()

    prefetcher = trainer.CudaBatchPrefetcher(
        tr_pre.train_dataload, tr_pre._unpack_batch, tr_pre.device
    )
    assert len(prefetcher) == len(tr_ref.train_dataload)
    for (di_r, b_r), (di_p, b_p) in zip(tr_ref.train_dataload, prefetcher, strict=True):
        assert torch.equal(di_r, di_p)
        xr, yr, *_ = tr_ref._unpack_batch(b_r)
        xp, yp, *_ = tr_pre._unpack_batch(b_p)
        assert torch.equal(xr, xp)
        assert torch.equal(yr, yp)

    tr_ref.tqdm_total = len(tr_ref.train_dataload)
    tr_ref.log_progress = True
    tr_pre.tqdm_total = len(tr_pre.train_dataload)
    tr_pre.log_progress = True
    tr_ref._train_epoch(0)
    tr_pre._train_epoch(0)
    assert tr_ref.train_metrics[0].compute()["loss"] == pytest.approx(
        tr_pre.train_metrics[0].compute()["loss"], rel=1e-6, abs=1e-6
    )
    for p_ref, p_pre in zip(tr_ref.model.parameters(), tr_pre.model.parameters(), strict=True):
        torch.testing.assert_close(p_ref, p_pre, rtol=1e-6, atol=1e-6)


def test_compiled_poisson_tree_loss_parity(tmp_path) -> None:
    """Compiled PoissonTreeLoss matches eager reference across Final(channels_last=True/False)."""
    torch.manual_seed(11)
    loss_eager = metrics.PoissonTreeLoss(
        total_weight=1.0,
        split_knee=8,
        split_step=0.085,
        weight_range=10,
        weight_exp=8,
    )
    loss_compiled = torch.compile(
        metrics.PoissonTreeLoss(
            total_weight=1.0,
            split_knee=8,
            split_step=0.085,
            weight_range=10,
            weight_exp=8,
        ),
        dynamic=False,
    )
    y_true = (torch.rand(2, 4, 32) * 5.0).to(torch.float16)
    for cl in (False, True):
        f = blocks.Final(16, 4, channels_last=cl)
        x_in = torch.randn(2, 16, 32, requires_grad=True)
        x_c = x_in.detach().clone().requires_grad_(True)
        f_c = blocks.Final(16, 4, channels_last=cl)
        f_c.load_state_dict(f.state_dict())

        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            l_e = loss_eager(f(x_in), y_true)
            l_c = loss_compiled(f_c(x_c), y_true)
        l_e.backward()
        l_c.backward()
        torch.testing.assert_close(l_e, l_c, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(x_in.grad, x_c.grad, rtol=1e-4, atol=1e-4)

    # Multi-step training parity with compile=True vs eager on PoissonTreeLoss
    data_dir = _make_tiny_dataset(tmp_path / "data", n_seqs=8, seq_len=512, num_targets=4)
    base_cfg = {
        "batch_size": 2,
        "optimizer": "adamw",
        "schedule": "cosine",
        "learning_rate": 1e-3,
        "warmup_steps": 1,
        "train_epochs_max": 1,
        "loss": "poisson_tree",
        "split_knee": 8,
        "split_step": 0.085,
        "weight_range": 10,
        "weight_exp": 8,
        "mix_dtype": "bfloat16",
        "uint8_seq": True,
        "keep_y_fp16": True,
        "defer_metric_sync": True,
        "seed": 23,
        "num_workers": 0,
    }
    model_cfg = {
        "seq_length": 512,
        "augment_rc": False,
        "trunk": [
            {"name": "ConvDNA", "in_channels": 4, "out_channels": 16, "kernel_size": 5, "pool_size": 2},
            {"name": "ConvTower", "in_channels": 16, "out_channels": 32, "kernel_size": 3, "pool_size": 2, "repeat": 3},
        ],
        "head_human": {"name": "Final", "in_channels": 32, "num_targets": 4, "channels_last": True},
    }
    m_eag = seqnn.SeqNN(model_cfg).model
    m_cmp = seqnn.SeqNN(model_cfg).model
    m_cmp.load_state_dict(m_eag.state_dict())

    tr_eag = trainer.Trainer(
        {**base_cfg, "compile": False},
        [dataset.SeqDataset(data_dir, "train", mode="train", uint8_seq=True, seed=23)],
        [],
        str(tmp_path / "eag"),
    )
    tr_eag.model = m_eag.to(tr_eag.device)
    tr_eag._setup_optimization()
    tr_eag._init_metrics()
    tr_eag.model.train()

    tr_cmp = trainer.Trainer(
        {**base_cfg, "compile": True},
        [dataset.SeqDataset(data_dir, "train", mode="train", uint8_seq=True, seed=23)],
        [],
        str(tmp_path / "cmp"),
    )
    tr_cmp.model = m_cmp.to(tr_cmp.device)
    tr_cmp._setup_optimization()
    tr_cmp._init_metrics()
    tr_cmp.model.train()

    tr_eag.tqdm_total = len(tr_eag.train_dataload)
    tr_eag.log_progress = True
    tr_cmp.tqdm_total = len(tr_cmp.train_dataload)
    tr_cmp.log_progress = True
    tr_eag._train_epoch(0)
    tr_cmp._train_epoch(0)
    assert tr_eag.train_metrics[0].compute()["loss"] == pytest.approx(
        tr_cmp.train_metrics[0].compute()["loss"], rel=1e-3, abs=1e-3
    )


def test_mbconv_nlc_and_hydra_shift_fp64_parity() -> None:
    """MBConvBlock(nlc_dwconv=True) and F.pad Hydra shift/D match reference to fp64 precision."""
    import torch.nn.functional as F

    torch.manual_seed(5)
    x = torch.randn(2, 32, 64, dtype=torch.float64, requires_grad=True)
    x_nlc = x.detach().clone().requires_grad_(True)
    mb_ref = blocks.MBConvBlock(32, expand=1.5, kernel_size=7, gated=True, nlc_dwconv=False).double()
    mb_nlc = blocks.MBConvBlock(32, expand=1.5, kernel_size=7, gated=True, nlc_dwconv=True).double()
    mb_nlc.load_state_dict(mb_ref.state_dict())

    y_ref = mb_ref(x)
    y_nlc = mb_nlc(x_nlc)
    torch.testing.assert_close(y_ref, y_nlc, rtol=1e-12, atol=1e-12)
    y_ref.sum().backward()
    y_nlc.sum().backward()
    torch.testing.assert_close(x.grad, x_nlc.grad, rtol=1e-12, atol=1e-12)

    # Verify fast_hydra roll-free shift + D broadcast equivalence
    batch, seqlen, nheads, headdim = 2, 16, 4, 8
    d_inner = nheads * headdim
    y = torch.randn(2 * batch, seqlen, nheads, headdim, dtype=torch.float64)
    x_og = torch.randn(batch, seqlen, d_inner, dtype=torch.float64)
    w_d = torch.randn(nheads, d_inner, dtype=torch.float64)
    b_d = torch.randn(nheads, dtype=torch.float64)

    y0 = y.reshape(2 * batch, seqlen, d_inner).clone()
    y0 = torch.roll(y0, shifts=1, dims=1)
    y0[:, 0, :] = 0.0
    out_ref = (
        y0[:batch]
        + torch.flip(y0[batch:], (1,))
        + x_og * F.linear(x_og, w_d, bias=b_d).repeat_interleave(headdim, dim=-1)
    )

    y1 = y.reshape(2 * batch, seqlen, d_inner)
    y_fw = F.pad(y1[:batch, :-1, :], (0, 0, 1, 0))
    y_bw = F.pad(torch.flip(y1[batch:, :-1, :], (1,)), (0, 0, 0, 1))
    d_term = F.linear(x_og, w_d, bias=b_d).unsqueeze(-1)
    y_skip = (x_og.reshape(batch, seqlen, nheads, headdim) * d_term).reshape(batch, seqlen, d_inner)
    out_fast = y_fw + y_bw + y_skip
    torch.testing.assert_close(out_ref, out_fast, rtol=1e-12, atol=1e-12)


def test_gpu_rc_matches_cpu_rc_bit_exact(tmp_path) -> None:
    """gpu_rc=True produces bit-identical targets and training trajectories vs CPU RC flip."""
    data_dir = _make_tiny_dataset(tmp_path / "data", n_seqs=8, seq_len=512, num_targets=4)
    cfg = {
        "batch_size": 2,
        "optimizer": "adamw",
        "schedule": "cosine",
        "learning_rate": 1e-3,
        "warmup_steps": 1,
        "train_epochs_max": 1,
        "loss": "poisson",
        "mix_dtype": "bfloat16",
        "uint8_seq": True,
        "keep_y_fp16": True,
        "defer_metric_sync": True,
        "seed": 31,
        "num_workers": 0,
    }
    model_cfg = {
        "seq_length": 512,
        "augment_rc": False,
        "trunk": [
            {"name": "ConvDNA", "in_channels": 4, "out_channels": 16, "kernel_size": 5, "pool_size": 2},
            {"name": "ConvTower", "in_channels": 16, "out_channels": 32, "kernel_size": 3, "pool_size": 2, "repeat": 3},
        ],
        "head_human": {"name": "Final", "in_channels": 32, "num_targets": 4},
    }
    m_cpu = seqnn.SeqNN(model_cfg).model
    m_gpu = seqnn.SeqNN(model_cfg).model
    m_gpu.load_state_dict(m_cpu.state_dict())

    tr_cpu = trainer.Trainer(
        cfg,
        [dataset.SeqDataset(data_dir, "train", mode="train", uint8_seq=True, gpu_rc=False, seed=31)],
        [],
        str(tmp_path / "cpu"),
    )
    tr_cpu.model = m_cpu.to(tr_cpu.device)
    tr_cpu._setup_optimization()
    tr_cpu._init_metrics()
    tr_cpu.model.train()

    tr_gpu = trainer.Trainer(
        {**cfg, "gpu_rc": True, "async_h2d": True},
        [dataset.SeqDataset(data_dir, "train", mode="train", uint8_seq=True, gpu_rc=True, seed=31)],
        [],
        str(tmp_path / "gpu"),
    )
    tr_gpu.model = m_gpu.to(tr_gpu.device)
    tr_gpu._setup_optimization()
    tr_gpu._init_metrics()
    tr_gpu.model.train()

    for (di_c, b_c), (di_g, b_g) in zip(tr_cpu.train_dataload, tr_gpu.train_dataload, strict=True):
        xc, yc, *_ = tr_cpu._unpack_batch(b_c, di=int(di_c[0].item()))
        xg, yg, *_ = tr_gpu._unpack_batch(b_g, di=int(di_g[0].item()))
        assert torch.equal(xc, xg)
        assert torch.equal(yc, yg)

    tr_cpu.tqdm_total = len(tr_cpu.train_dataload)
    tr_cpu.log_progress = True
    tr_gpu.tqdm_total = len(tr_gpu.train_dataload)
    tr_gpu.log_progress = True
    tr_cpu._train_epoch(0)
    tr_gpu._train_epoch(0)
    assert tr_cpu.train_metrics[0].compute()["loss"] == pytest.approx(
        tr_gpu.train_metrics[0].compute()["loss"], rel=1e-6, abs=1e-6
    )


def test_fast_tree_loss_fp64_parity() -> None:
    """fast_tree=True matches PoissonTreeLoss forward and gradients to fp64 precision."""
    torch.manual_seed(13)
    kwargs = dict(total_weight=1.0, split_knee=32, split_step=0.085, weight_range=10, weight_exp=8)
    l_ref = metrics.PoissonTreeLoss(**kwargs, fast_tree=False)
    l_fast = metrics.PoissonTreeLoss(**kwargs, fast_tree=True)
    l_fast_cmp = torch.compile(l_fast, backend="aot_eager", fullgraph=True)

    yp_ref = (torch.rand(2, 12, 1536, dtype=torch.float64) + 0.05).requires_grad_(True)
    yp_fast = yp_ref.detach().clone().requires_grad_(True)
    yp_cmp = yp_ref.detach().clone().requires_grad_(True)
    yt = torch.rand(2, 12, 1536, dtype=torch.float64) * 5.0
    tw = torch.rand(1, 12, dtype=torch.float64)

    v_ref = l_ref(yp_ref, yt, tw)
    v_fast = l_fast(yp_fast, yt, tw)
    v_cmp = l_fast_cmp(yp_cmp, yt, tw)
    v_ref.backward()
    v_fast.backward()
    v_cmp.backward()
    torch.testing.assert_close(v_ref, v_fast, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(v_ref, v_cmp, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(yp_ref.grad, yp_fast.grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(yp_ref.grad, yp_cmp.grad, rtol=1e-12, atol=1e-12)


def test_bi_ema_scan_custom_op_and_grad() -> None:
    """bi_ema_scan custom_op matches reference forward/backward and compiles cleanly."""
    from baskerville import triton_bi_ema

    torch.manual_seed(29)
    for seqlen in (100, 128):
        bsz, nheads, headdim = 2, 4, 16
        x0 = torch.randn(bsz, seqlen, nheads, headdim, dtype=torch.float32) * 0.3
        dt0 = torch.nn.functional.softplus(
            torch.randn(bsz, seqlen, 2 * nheads, dtype=torch.float32)
        )
        A0 = -torch.exp(torch.randn(nheads, dtype=torch.float32) * 0.5)
        BC0 = torch.randn(bsz, seqlen, 4, dtype=torch.float32) * 0.3
        d0 = torch.randn(bsz, seqlen, nheads, dtype=torch.float32) * 0.3
        dy = torch.randn_like(x0)

        refs = [t.clone().requires_grad_(True) for t in (x0, dt0, A0, BC0, d0)]
        y_ref = triton_bi_ema.bi_ema_scan_ref(*refs)
        g_ref = torch.autograd.grad(y_ref, refs, dy)

        ops = [t.clone().requires_grad_(True) for t in (x0, dt0, A0, BC0, d0)]
        compiled_scan = torch.compile(
            triton_bi_ema.bi_ema_scan, backend="aot_eager", fullgraph=True
        )
        y_op = compiled_scan(*ops)
        g_op = torch.autograd.grad(y_op, ops, dy)

        torch.testing.assert_close(y_ref, y_op, rtol=1e-5, atol=1e-5)
        for gr, go in zip(g_ref, g_op, strict=True):
            torch.testing.assert_close(gr, go, rtol=1e-5, atol=1e-5)


def test_hydra_triton_cpu_parity(monkeypatch) -> None:
    """Hydra(hydra_triton=True) matches fast_hydra=True forward & all parameter grads."""
    from baskerville import layers

    class _DummyRMSNormGated(torch.nn.Module):
        def __init__(self, d, eps=1e-5, norm_before_gate=True, **kwargs):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(d))
            self.eps = eps

        def forward(self, x, z):
            n = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return n * self.weight * torch.nn.functional.silu(z)

    def _ref_mamba_scan(x, dt, A, B, C, chunk_size=64, D=None, z=None, **kwargs):
        # Reference discrete SSD recurrence for ngroups=1, d_state=1
        bsz, seqlen, nheads, headdim = x.shape
        x_f, dt_f, A_f = x.float(), dt.float(), A.float().view(1, nheads, 1)
        B_s = B.float().view(bsz, seqlen, 1, 1)
        C_s = C.float().view(bsz, seqlen, 1, 1)
        s = x_f.new_zeros((bsz, nheads, headdim))
        ys = []
        for t in range(seqlen):
            a = torch.exp(A_f * dt_f[:, t].unsqueeze(-1))
            u = (dt_f[:, t].unsqueeze(-1) * B_s[:, t]) * x_f[:, t]
            s = a * s + u
            ys.append(C_s[:, t] * s)
        return torch.stack(ys, dim=1).to(x.dtype)

    monkeypatch.setattr(layers, "RMSNormGated", _DummyRMSNormGated)
    monkeypatch.setattr(layers, "mamba_chunk_scan_combined", _ref_mamba_scan)

    torch.manual_seed(37)
    m_ref = layers.Hydra(d_model=32, d_state=1, d_conv=5, expand=2, headdim=16, ngroups=1, fast_hydra=True)
    m_tri = layers.Hydra(d_model=32, d_state=1, d_conv=5, expand=2, headdim=16, ngroups=1, fast_hydra=True, hydra_triton=True)
    m_tri.load_state_dict(m_ref.state_dict())

    u_ref = torch.randn(2, 97, 32, dtype=torch.float32, requires_grad=True)
    u_tri = u_ref.detach().clone().requires_grad_(True)
    y_ref = m_ref(u_ref)
    y_tri = m_tri(u_tri)
    torch.testing.assert_close(y_ref, y_tri, rtol=1e-5, atol=1e-5)

    go = torch.randn_like(y_ref)
    y_ref.backward(go)
    y_tri.backward(go)
    torch.testing.assert_close(u_ref.grad, u_tri.grad, rtol=1e-5, atol=1e-5)
    for (n, p_ref), (_, p_tri) in zip(m_ref.named_parameters(), m_tri.named_parameters(), strict=True):
        torch.testing.assert_close(p_ref.grad, p_tri.grad, rtol=1e-5, atol=1e-5, msg=n)


def test_stem_conv2d_cl_fast_pool2_fp64_parity() -> None:
    """fast_pool2=True matches MaxPool2d((1, 2), ceil_mode=True) bit-exact on even & odd L."""
    torch.manual_seed(41)
    for seq_len in (256, 259):
        m_ref = blocks.StemConv2dCL(
            in_channels=4, init_channels=16, out_channels=32,
            init_kernel_size=5, kernel_size=3, divisible_by=8, repeat=2, fast_pool2=False,
        ).double()
        m_fp2 = blocks.StemConv2dCL(
            in_channels=4, init_channels=16, out_channels=32,
            init_kernel_size=5, kernel_size=3, divisible_by=8, repeat=2, fast_pool2=True,
        ).double()
        m_fp2.load_state_dict(m_ref.state_dict())

        x_ref = torch.randn(2, 4, seq_len, dtype=torch.float64, requires_grad=True)
        x_fp2 = x_ref.detach().clone().requires_grad_(True)
        y_ref = m_ref(x_ref)
        y_fp2 = m_fp2(x_fp2)
        torch.testing.assert_close(y_ref, y_fp2, rtol=1e-12, atol=1e-12)

        go = torch.randn_like(y_ref)
        y_ref.backward(go)
        y_fp2.backward(go)
        torch.testing.assert_close(x_ref.grad, x_fp2.grad, rtol=1e-12, atol=1e-12)
        for (n, p_ref), (_, p_fp2) in zip(m_ref.named_parameters(), m_fp2.named_parameters(), strict=True):
            torch.testing.assert_close(p_ref.grad, p_fp2.grad, rtol=1e-12, atol=1e-12, msg=n)


def test_qmap_apply_triton_cpu_parity() -> None:
    """qmap_apply_triton custom_op matches qmap_apply forward, grad, and boundary clamping."""
    from baskerville import triton_qmap

    torch.manual_seed(43)
    t_cnt, k_cnt, n_cnt = 4, 256, 513
    xk = torch.cumsum(torch.rand(t_cnt, k_cnt) + 0.05, dim=-1)
    qk = torch.cumsum(torch.rand(t_cnt, k_cnt) * 0.2 + 0.01, dim=-1)
    x_base = torch.randn(t_cnt, n_cnt) * 20.0 + xk.mean(dim=-1, keepdim=True)
    # Include exact knot values and out-of-range clamped points
    x_base[:, 0] = xk[:, 0] - 1.0
    x_base[:, 1] = xk[:, 0]
    x_base[:, 2] = xk[:, 17]
    x_base[:, 3] = xk[:, -1]
    x_base[:, 4] = xk[:, -1] + 5.0
    dy = torch.randn_like(x_base)

    xr = x_base.clone().requires_grad_(True)
    yr = metrics.qmap_apply(xr, xk, qk)
    gr = torch.autograd.grad(yr, xr, dy)[0]

    xo = x_base.clone().requires_grad_(True)
    compiled_qmap = torch.compile(
        triton_qmap.qmap_apply_triton, backend="aot_eager", fullgraph=True
    )
    yo = compiled_qmap(xo, xk, qk)
    go = torch.autograd.grad(yo, xo, dy)[0]
    torch.testing.assert_close(yr, yo, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(gr, go, rtol=1e-6, atol=1e-6)

    # Also verify FakeTensor autograd/AOT tracing of the Triton custom_op path itself
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import make_fx

    with FakeTensorMode():
        fx_x = torch.randn(4, 513, requires_grad=True)
        fx_xk = torch.randn(4, 256)
        fx_qk = torch.randn(4, 256)

        def _loss(t):
            return triton_qmap._qmap_apply_fwd_op(t, fx_xk, fx_qk, True)[0].sum()

        gm = make_fx(lambda t: torch.autograd.grad(_loss(t), t)[0])(fx_x)
        assert any(
            "qmap_apply_bwd" in str(n.target) for n in gm.graph.nodes
        )
