"""Unit and parity tests for baskerville.delta_hydra (ExactDeltaHydra)."""

import copy
import json
import pathlib
from types import SimpleNamespace

import pandas as pd
import pytest
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F

from baskerville import delta_hydra as dh
from baskerville import layers
from baskerville import seqnn

DATA_DIR = pathlib.Path(__file__).parent / "data"


def _make_hydra_seqnn(
    *,
    seq_length=16384,
    num_targets=4,
    repeat=2,
    d_state=1,
    ngroups=1,
    headdim=8,
    chunk_size=16,
    layer_scale=0,
    act_func="silu",
    output_act="softplus",
    output_slice=None,
    strand_pair=None,
    extra_stem=None,
    learnable_init_states=False,
    dt_limit=(0.0, float("inf")),
    seed=0,
):
    params = json.loads((DATA_DIR / "params_sc3.json").read_text())["model"]
    params = copy.deepcopy(params)
    params["seq_length"] = seq_length
    params["act_func"] = act_func
    if extra_stem is not None:
        params["trunk"].append(extra_stem)
    params["trunk"].append(
        dict(
            name="HydraTower",
            channels=32,
            repeat=repeat,
            d_state=d_state,
            ngroups=ngroups,
            headdim=headdim,
            chunk_size=chunk_size,
            layer_scale=layer_scale,
            act_func=act_func,
            learnable_init_states=learnable_init_states,
            dt_limit=dt_limit,
        )
    )
    params["head"] = dict(
        name="Final",
        in_channels=32,
        num_targets=num_targets,
        output_act=output_act,
    )
    if strand_pair is not None:
        params["strand_pair"] = strand_pair
    torch.manual_seed(seed)
    model = seqnn.SeqNN(params, output_slice=output_slice)
    model.set_device("cpu")
    model.model.eval()
    with torch.no_grad():
        for m in model.model.modules():
            if isinstance(m, layers.Hydra):
                m.A_log.uniform_(-1.0, 1.0)
            if isinstance(m, nn.BatchNorm1d):
                m.running_mean.normal_(0.0, 0.2)
                m.running_var.uniform_(0.5, 2.0)
    return model


def _random_1hot(batch, length, seed=42):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, 4, (batch, length), generator=g)
    return F.one_hot(idx, num_classes=4).transpose(1, 2).float()


def _mutate_snv(x_ref, pos, new_nt=None):
    x_alt = x_ref.clone()
    cur = int(x_alt[0, :, pos].argmax().item())
    nt = (cur + 1) % 4 if new_nt is None else new_nt
    x_alt[0, :, pos] = 0.0
    x_alt[0, nt, pos] = 1.0
    return x_alt


def _spearman_flat(a, b):
    return spearmanr(a.flatten().cpu().numpy(), b.flatten().cpu().numpy()).statistic


def test_softplus_delta_fp32_negative_tail():
    x = torch.tensor([-10.0, -15.0, -17.0, -20.0])
    dx = torch.tensor([[1e-6], [0.1], [-0.1]])
    for beta in (1.0, 2.5):
        expected = F.softplus(x.double() + dx.double(), beta=beta) - F.softplus(
            x.double(), beta=beta
        )
        torch.testing.assert_close(
            dh.softplus_delta(x, dx, beta=beta), expected.float(), rtol=1e-6, atol=0
        )


def test_primitives_match_float64_reference():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 32, generator=g, dtype=torch.float64)
    for mag in (1e-6, 1e-3, 0.1, 5.0):
        dx = mag * torch.randn(64, 32, generator=g, dtype=torch.float64)

        ref_silu = F.silu(x + dx) - F.silu(x)
        torch.testing.assert_close(
            dh.silu_delta(x, dx), ref_silu, rtol=1e-10, atol=1e-13
        )

        ref_sig = torch.sigmoid(x + dx) - torch.sigmoid(x)
        torch.testing.assert_close(
            dh.sigmoid_delta(x, dx), ref_sig, rtol=1e-10, atol=1e-13
        )

        for beta in (1.0, 2.5):
            ref_sp = F.softplus(x + dx, beta=beta) - F.softplus(x, beta=beta)
            torch.testing.assert_close(
                dh.softplus_delta(x, dx, beta=beta), ref_sp, rtol=1e-10, atol=1e-13
            )

        for approx in ("none", "tanh"):
            ref_gelu = F.gelu(x + dx, approximate=approx) - F.gelu(
                x, approximate=approx
            )
            # 2nd-order Taylor for |dx| < 1e-3 has O(|dx|^3) ~ 1e-10 truncation error.
            torch.testing.assert_close(
                dh.gelu_delta(x, dx, approximate=approx),
                ref_gelu,
                rtol=1e-6,
                atol=1e-9,
            )

        w = torch.randn(32, generator=g, dtype=torch.float64)
        b = torch.randn(32, generator=g, dtype=torch.float64)
        z = torch.randn(64, 32, generator=g, dtype=torch.float64)
        dz = mag * torch.randn(64, 32, generator=g, dtype=torch.float64)

        def _rms(t, weight=w):
            return t * torch.rsqrt(t.square().mean(-1, keepdim=True) + 1e-5) * weight

        ref_y, ref_dy = _rms(x), _rms(x + dx) - _rms(x)
        y_got, dy_got = dh.rmsnorm_delta(x, dx, w, eps=1e-5)
        torch.testing.assert_close(y_got, ref_y, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(dy_got, ref_dy, rtol=1e-10, atol=1e-12)

        for norm_before in (True, False):
            if norm_before:
                r0 = _rms(x) * F.silu(z)
                r1 = _rms(x + dx) * F.silu(z + dz)
            else:
                r0 = _rms(x * F.silu(z))
                r1 = _rms((x + dx) * F.silu(z + dz))
            yg, dyg = dh.rmsnorm_gated_delta(
                x, dx, z, dz, w, eps=1e-5, norm_before_gate=norm_before
            )
            torch.testing.assert_close(yg, r0, rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(dyg, r1 - r0, rtol=1e-9, atol=1e-12)

        ln = nn.LayerNorm(32, eps=1e-5).double()
        with torch.no_grad():
            ln.weight.copy_(w)
            ln.bias.copy_(b)
        torch.testing.assert_close(
            dh._apply_norm_delta(ln, x, dx, channel_last=True),
            ln(x + dx) - ln(x),
            rtol=1e-9,
            atol=1e-12,
        )


def test_exp_decay_delta_extreme_values():
    dt_ref = torch.tensor([1e-4, 0.01, 100.0, 0.5], dtype=torch.float64)
    dt_alt = torch.tensor([1e-4 + 1e-9, 0.05, 0.5, 100.0], dtype=torch.float64)
    ddt = dt_alt - dt_ref
    a_vec = torch.tensor([-2.0, -1.0, -5.0, -5.0], dtype=torch.float64)
    got = dh.exp_decay_delta(dt_ref, ddt, dt_alt, a_vec)
    ref = torch.exp(dt_alt * a_vec) - torch.exp(dt_ref * a_vec)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, ref, rtol=1e-12, atol=1e-15)


def test_apply_norm_delta_eval_bn_identity_and_errors():
    x = torch.randn(2, 8, 16)
    dx = 0.01 * torch.randn(2, 8, 16)

    torch.testing.assert_close(
        dh._apply_norm_delta(nn.Identity(), x, dx, channel_last=False), dx
    )

    bn = nn.BatchNorm1d(8).eval()
    with torch.no_grad():
        bn.running_mean.normal_()
        bn.running_var.uniform_(0.5, 2.0)
        bn.weight.uniform_(0.5, 1.5)
    torch.testing.assert_close(
        dh._apply_norm_delta(bn, x, dx, channel_last=False),
        bn(x + dx) - bn(x),
        rtol=1e-5,
        atol=1e-6,
    )

    with pytest.raises(ValueError, match="channel_last"):
        dh._apply_norm_delta(bn, x, dx, channel_last=True)

    with pytest.raises(ValueError, match="eval mode"):
        dh._apply_norm_delta(nn.BatchNorm1d(8).train(), x, dx, channel_last=False)

    from baskerville.condnorm import CondBatchNorm1d

    with pytest.raises(ValueError, match="CondBatchNorm1d"):
        dh._apply_norm_delta(CondBatchNorm1d(2, 8), x, dx, channel_last=False)

    sp_norm = layers.Norm("batch_sp", in_dim=8, num_species=2)
    with pytest.raises(ValueError, match="Species-specific"):
        dh._apply_norm_delta(sp_norm, x, dx, channel_last=False)

    with pytest.raises(ValueError, match="channel_last"):
        dh._apply_norm_delta(nn.LayerNorm(16), x, dx, channel_last=False)


def test_exact_delta_hydra_local_full_and_mixed_parity():
    model = _make_hydra_seqnn(
        seq_length=16384,
        repeat=2,
        layer_scale=0.1,
        extra_stem=dict(name="MBConvBlock", channels=32, kernel_size=7, gated=True),
    )
    delta_model = dh.ExactDeltaHydra(model)
    assert delta_model.compute_dtype == torch.float32
    assert delta_model.stem_stride == 32
    assert delta_model.local_patch_bp == 4096

    x_ref = _random_1hot(1, 16384, seed=1)
    ref_cache = delta_model.cache_reference(x_ref)
    assert len(ref_cache.blocks) == 2

    with torch.no_grad():
        ref_out = model.model(x_ref).coverage

    # Single-SNV local patch covering both interior and sequence boundaries.
    rel_bps = [0, 5, 8000, 16383]
    x_alts = torch.cat([_mutate_snv(x_ref, bp) for bp in rel_bps], dim=0)
    with torch.no_grad():
        expected = model.model(x_alts).coverage - ref_out
    got_local = delta_model.forward_delta(x_ref, x_alts, ref_cache, rel_bps=rel_bps)
    torch.testing.assert_close(got_local, expected, rtol=1e-4, atol=1e-4)
    # Compare Spearman on non-cancelled entries (naive FP32 cancels distal diffs to 0).
    mask = expected.abs() > 1e-5
    assert mask.any()
    assert _spearman_flat(got_local[mask], expected[mask]) > 0.99999

    # Multi-mutation full-stem mode (mimicking multi-ism / MNVs).
    x_multi = x_ref.repeat(2, 1, 1)
    for bp in range(500, 15500, 750):
        x_multi[0] = _mutate_snv(x_multi[0:1], bp)[0]
        x_multi[1] = _mutate_snv(x_multi[1:2], bp + 13)[0]
    with torch.no_grad():
        expected_multi = model.model(x_multi).coverage - ref_out
    got_full = delta_model.forward_delta(x_ref, x_multi, ref_cache, rel_bps=None)
    torch.testing.assert_close(got_full, expected_multi, rtol=1e-4, atol=1e-4)

    # Mixed batch: local patch + full-window fallback in one call.
    x_mixed = torch.cat([x_alts[:1], x_multi[:1], x_alts[2:3]], dim=0)
    expected_mixed = torch.cat([expected[:1], expected_multi[:1], expected[2:3]], dim=0)
    got_mixed = delta_model.forward_delta(
        x_ref, x_mixed, ref_cache, rel_bps=[rel_bps[0], None, rel_bps[2]]
    )
    torch.testing.assert_close(got_mixed, expected_mixed, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "act_func,output_act", [("gelu", "linear"), ("silu", "sigmoid")]
)
def test_exact_delta_hydra_activations(act_func, output_act):
    model = _make_hydra_seqnn(
        seq_length=4096, repeat=1, act_func=act_func, output_act=output_act, seed=3
    )
    delta_model = dh.ExactDeltaHydra(model)
    x_ref = _random_1hot(1, 4096, seed=7)
    x_alt = _mutate_snv(x_ref, 2000)
    ref_cache = delta_model.cache_reference(x_ref)
    with torch.no_grad():
        expected = model.model(x_alt).coverage - model.model(x_ref).coverage
    got = delta_model.forward_delta(x_ref, x_alt, ref_cache, rel_bps=[2000])
    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-4)


def test_exact_delta_hydra_output_slice_and_autocast_and_compile_unwrap():
    model = _make_hydra_seqnn(
        seq_length=4096, num_targets=4, repeat=1, output_slice=[1, 3], seed=5
    )
    # Wrap model in a dummy object carrying _orig_mod like torch.compile.
    compiled_stub = SimpleNamespace(_orig_mod=model.model)
    delta_model = dh.ExactDeltaHydra(compiled_stub)

    x_ref = _random_1hot(1, 4096, seed=9)
    x_alt = _mutate_snv(x_ref, 1234)
    ref_cache = delta_model.cache_reference(x_ref)
    got_plain = delta_model.forward_delta(x_ref, x_alt, ref_cache, rel_bps=[1234])
    assert got_plain.shape[1] == 2

    with torch.autocast("cpu", dtype=torch.bfloat16):
        ref_ac = delta_model.cache_reference(x_ref)
        got_ac = delta_model.forward_delta(x_ref, x_alt, ref_ac, rel_bps=[1234])
    assert torch.equal(got_ac, got_plain)

    with torch.no_grad():
        expected = model.model(x_alt).coverage - model.model(x_ref).coverage
    torch.testing.assert_close(got_plain, expected, rtol=1e-4, atol=1e-4)


def test_delta_window_preserves_transformed_reference_without_rc():
    model = _make_hydra_seqnn(seq_length=8192, repeat=1)
    targets = pd.DataFrame({"sum_stat": ["sum_sqrt", "sum_exp75", "mean", "sum"]})
    x = _random_1hot(1, 8192)
    win = dh.ExactDeltaHydra(model).prepare_window(
        model, x, targets_df=targets, slice_from_flanks=True
    )
    # A zero delta must survive untransform even when it writes tracks in place.
    alt = win.predict_alts(x, rel_bps=[4000])[0][0]
    torch.testing.assert_close(alt, win.ref_cov[0], rtol=0, atol=0)


def test_delta_window_rc_shifts_strand_pair_and_flanks():
    import numpy as np

    model = _make_hydra_seqnn(
        seq_length=4096,
        num_targets=4,
        repeat=2,
        strand_pair=np.array([3, 2, 1, 0]),
        seed=11,
    )
    model.ensemble_rc = True
    shifts = [-1, 0, 1]
    model.ensemble_shifts = shifts
    delta_model = dh.ExactDeltaHydra(model)

    # 1. ISM mode (slice_from_flanks=False): average shifts + RC before untransform.
    x_ref = _random_1hot(1, 4096, seed=12)
    rel_bps = [0, 2000, 4095]
    x_alts = torch.cat([_mutate_snv(x_ref, bp) for bp in rel_bps], dim=0)
    win = delta_model.prepare_window(
        model, x_ref, head=0, shifts=shifts, targets_df=None, slice_from_flanks=False
    )
    for _, _, fwd, _, rc in win._entries:
        assert fwd.blocks is None and rc.blocks is None
    with torch.no_grad():
        expected_ref = model(x_ref, 0).coverage.squeeze(0)
        expected_alts = [
            model(x_alts[i : i + 1], 0).coverage.squeeze(0) for i in range(3)
        ]
    torch.testing.assert_close(win.ref_cov, expected_ref, rtol=1e-4, atol=1e-4)
    got_alts = win.predict_alts(x_alts, rel_bps=rel_bps)
    for got, exp in zip(got_alts, expected_alts, strict=True):
        torch.testing.assert_close(got, exp, rtol=1e-4, atol=1e-4)

    # 2. SNP mode (slice_from_flanks=True): shifts happen outside SeqNN.
    model.ensemble_shifts = [0]
    flank = 2
    x_ref_f = _random_1hot(1, 4096 + 2 * flank, seed=13)
    rel_bps_f = [10, 2048, 4090]
    x_alts_f = torch.cat([_mutate_snv(x_ref_f, flank + bp) for bp in rel_bps_f], dim=0)
    win_f = delta_model.prepare_window(
        model, x_ref_f, head=0, shifts=shifts, targets_df=None, slice_from_flanks=True
    )
    with torch.no_grad():
        for s_idx, s in enumerate(shifts):
            xr = x_ref_f[..., flank - s : flank - s + 4096]
            torch.testing.assert_close(
                win_f.ref_cov[s_idx],
                model(xr, 0).coverage.squeeze(0),
                rtol=1e-4,
                atol=1e-4,
            )
    got_alts_f = win_f.predict_alts(x_alts_f, rel_bps=rel_bps_f)
    for i, got_list in enumerate(got_alts_f):
        for s_idx, s in enumerate(shifts):
            xa = x_alts_f[i : i + 1, ..., flank - s : flank - s + 4096]
            with torch.no_grad():
                exp = model(xa, 0).coverage.squeeze(0)
            torch.testing.assert_close(got_list[s_idx], exp, rtol=1e-4, atol=1e-4)

    # Batch size 1 matches batch size 3 identically.
    got_single = [
        win_f.predict_alts(x_alts_f[i : i + 1], rel_bps=[rel_bps_f[i]])[0]
        for i in range(3)
    ]
    for a, b in zip(got_alts_f, got_single, strict=True):
        for sa, sb in zip(a, b, strict=True):
            torch.testing.assert_close(sa, sb, rtol=1e-6, atol=1e-6)


def test_validation_rejects_unsupported_models_and_options():
    with pytest.raises(ValueError, match="d_state=1"):
        dh.ExactDeltaHydra(_make_hydra_seqnn(seq_length=1024, d_state=4))
    with pytest.raises(ValueError, match="ngroups=1"):
        dh.ExactDeltaHydra(_make_hydra_seqnn(seq_length=1024, ngroups=2))
    with pytest.raises(ValueError, match="learnable_init_states"):
        dh.ExactDeltaHydra(
            _make_hydra_seqnn(seq_length=1024, learnable_init_states=True)
        )
    with pytest.raises(ValueError, match="dt_limit"):
        dh.ExactDeltaHydra(_make_hydra_seqnn(seq_length=1024, dt_limit=(0.0, 1.0)))
    with pytest.raises(ValueError, match="output_act"):
        dh.ExactDeltaHydra(_make_hydra_seqnn(seq_length=1024, output_act="softmax"))

    with pytest.raises(ValueError, match="local convolutional stem"):
        dh.ExactDeltaHydra(
            _make_hydra_seqnn(
                extra_stem=dict(
                    name="HydraTower", channels=32, repeat=1, d_state=1, headdim=8
                )
            )
        )

    # Non-Hydra trunk (standard ConvTower-only sc3 model).
    sc3_params = json.loads((DATA_DIR / "params_sc3.json").read_text())["model"]
    sc3_model = seqnn.SeqNN(sc3_params)
    sc3_model.model.eval()
    with pytest.raises(ValueError, match="HydraTower"):
        dh.ExactDeltaHydra(sc3_model)

    # Train mode.
    m = _make_hydra_seqnn(seq_length=1024)
    m.model.train()
    with pytest.raises(ValueError, match="eval mode"):
        dh.ExactDeltaHydra(m)

    # Hydra3 dummy subclass.
    class _DummyHydra3(layers.Hydra3):
        def __init__(self):
            nn.Module.__init__(self)

    m_h3 = _make_hydra_seqnn(seq_length=1024)
    m_h3.model.trunk[-1].blocks[0].hydra = _DummyHydra3()
    with pytest.raises(ValueError, match="Mamba-2"):
        dh.ExactDeltaHydra(m_h3)

    # Cropping unsupported.
    m_crop = _make_hydra_seqnn(seq_length=1024)
    m_crop.model.output_crop_bp = 32
    with pytest.raises(ValueError, match="output cropping"):
        dh.ExactDeltaHydra(m_crop)

    # CLI option validation.
    with pytest.raises(ValueError, match="--allow_tf32"):
        dh.validate_delta_hydra_options(
            mix_dtype=torch.float32, allow_tf32=True, delta_batch_size=4
        )
    with pytest.raises(ValueError, match="float16"):
        dh.validate_delta_hydra_options(
            mix_dtype=torch.float16, allow_tf32=False, delta_batch_size=4
        )
    with pytest.raises(ValueError, match="delta_batch_size"):
        dh.validate_delta_hydra_options(
            mix_dtype=torch.float32, allow_tf32=False, delta_batch_size=0
        )
    with pytest.raises(ValueError, match="gene/"):
        dh.validate_delta_hydra_options(
            mix_dtype=torch.float32,
            allow_tf32=False,
            delta_batch_size=4,
            gene_stats=["gene/logFC"],
        )


def _cuda_mamba_available():
    layers._import_mamba()
    return torch.cuda.is_available() and layers.mamba_chunk_scan_combined is not None


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.slow,
                pytest.mark.skipif(
                    not _cuda_mamba_available() or not torch.cuda.is_bf16_supported(),
                    reason="needs BF16 CUDA and mamba_ssm",
                ),
            ],
        ),
    ],
)
@torch.no_grad()
def test_exact_delta_hydra_bf16_parity(device):
    from baskerville.hardware import configure_float32_precision

    if device == "cuda":
        configure_float32_precision(strict_ieee=True)
    model = _make_hydra_seqnn(seq_length=16384, repeat=2, headdim=8, chunk_size=256)
    x_ref = _random_1hot(1, 16384, seed=21)
    rel_bps = [100, 8000, 16200]
    x_alts = torch.cat([_mutate_snv(x_ref, bp) for bp in rel_bps], dim=0)

    # Direct subtraction in FP32 loses small distal differences.
    oracle = copy.deepcopy(model.model).double()
    expected = oracle(x_alts.double()).coverage - oracle(x_ref.double()).coverage

    model.set_device(device)
    x_ref, x_alts = x_ref.to(device), x_alts.to(device)
    fp32 = dh.ExactDeltaHydra(model, compute_dtype=torch.float32)
    ref = fp32.cache_reference(x_ref)
    delta = fp32.forward_delta(x_ref, x_alts, ref, rel_bps=rel_bps)
    torch.testing.assert_close(delta.cpu(), expected.float(), rtol=1e-4, atol=1e-5)
    assert _spearman_flat(delta, expected) > 0.99999

    bf16 = dh.ExactDeltaHydra(model, compute_dtype=torch.bfloat16)
    got = bf16.forward_delta(x_ref, x_alts, ref, rel_bps=rel_bps)
    assert _spearman_flat(got, delta) > 0.995
    assert (got - delta).norm() / delta.norm() < 0.01
