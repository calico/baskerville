"""Exact dual-stream (h_ref, Δh) variant-effect scoring for Hydra (Mamba-2) models.

Caches strict IEEE FP32 reference intermediates once per window, then propagates
exact all-orders differences Δh through linear, convolutional, norm, activation,
and bidirectional SSD (d_state=1, ngroups=1) operations. Heavy projections and
the SSD scan run in compute_dtype (bfloat16 on CUDA, float32 on CPU) while
nonlinear difference identities stay in float32.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from baskerville import blocks
from baskerville import dna
from baskerville.hardware import assert_strict_ieee_fp32
from baskerville import layers

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


def _promote(x: Tensor) -> Tensor:
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


def _sigmoid_delta_fp(xf: Tensor, dxf: Tensor) -> tuple[Tensor, Tensor]:
    """Return (sigmoid(xf + dxf), sigmoid(xf + dxf) - sigmoid(xf)) without cancellation."""
    xp = xf + dxf
    s = torch.sigmoid(xf)
    sp = torch.sigmoid(xp)
    one_m_s = torch.sigmoid(-xf)
    one_m_sp = torch.sigmoid(-xp)
    ds_pos = one_m_s * sp * (-torch.expm1(-dxf.clamp_min(0.0)))
    ds_neg = s * one_m_sp * torch.expm1(dxf.clamp_max(0.0))
    return sp, torch.where(dxf >= 0.0, ds_pos, ds_neg)


def exp_decay_delta(
    dt_ref: Tensor, ddt: Tensor, dt_alt: Tensor, a_vec: Tensor
) -> Tensor:
    """Compute exp(dt_alt * a) - exp(dt_ref * a) without cancellation or 0 * inf NaNs."""
    a_ref = torch.exp(dt_ref * a_vec)
    a_alt = torch.exp(dt_alt * a_vec)
    delta_arg = ddt * a_vec
    use_expm1 = delta_arg < 10.0
    safe_arg = torch.where(use_expm1, delta_arg, torch.zeros_like(delta_arg))
    return torch.where(use_expm1, a_ref * torch.expm1(safe_arg), a_alt - a_ref)


def sigmoid_delta(x: Tensor, dx: Tensor) -> Tensor:
    """Exact all-orders cancellation-free sigmoid(x + dx) - sigmoid(x)."""
    _, ds = _sigmoid_delta_fp(_promote(x), _promote(dx))
    return ds.to(dx.dtype)


def silu_delta(x: Tensor, dx: Tensor) -> Tensor:
    """Exact all-orders cancellation-free silu(x + dx) - silu(x) via expm1."""
    xf, dxf = _promote(x), _promote(dx)
    sp, ds = _sigmoid_delta_fp(xf, dxf)
    return (dxf * sp + xf * ds).to(dx.dtype)


def softplus_delta(
    x: Tensor, dx: Tensor, *, beta: float = 1.0, threshold: float = 20.0
) -> Tensor:
    """Compute softplus(x + dx) - softplus(x) using expm1/log1p for |beta * dx| < 0.5."""
    if beta <= 0.0:
        raise ValueError(f"softplus_delta requires beta > 0, got {beta}.")
    xf, dxf = _promote(x), _promote(dx)
    scaled = not math.isclose(beta, 1.0, rel_tol=1e-6)
    uf = xf * beta if scaled else xf
    duf = dxf * beta if scaled else dxf
    small = duf.abs() < 0.5
    dus = torch.where(small, duf, torch.zeros_like(duf))
    exact_small = torch.log1p(torch.sigmoid(uf) * torch.expm1(dus))
    if scaled:
        exact_small = exact_small / beta
    exact_large = F.softplus(xf + dxf, beta=beta, threshold=threshold) - F.softplus(
        xf, beta=beta, threshold=threshold
    )
    return torch.where(small, exact_small, exact_large).to(dx.dtype)


def gelu_delta(x: Tensor, dx: Tensor, *, approximate: str = "none") -> Tensor:
    """Cancellation-free gelu(x + dx) - gelu(x) using 2nd-order Taylor for tiny |dx|."""
    xf, dxf = _promote(x), _promote(dx)
    small = dxf.abs() < 1e-3
    if approximate == "tanh":
        k = _SQRT_2_OVER_PI
        u = k * (xf + 0.044715 * xf.pow(3))
        du = k * (1.0 + 3.0 * 0.044715 * xf.pow(2))
        d2u = k * (6.0 * 0.044715 * xf)
        t = torch.tanh(u)
        sech2 = 1.0 - t * t
        d1 = 0.5 * (1.0 + t + xf * sech2 * du)
        d2 = sech2 * du + 0.5 * xf * sech2 * (d2u - 2.0 * t * du * du)
    else:
        cdf = 0.5 * (1.0 + torch.erf(xf * math.sqrt(0.5)))
        pdf = _INV_SQRT_2PI * torch.exp(-0.5 * xf * xf)
        d1 = cdf + xf * pdf
        d2 = pdf * (2.0 - xf * xf)
    taylor = dxf * (d1 + 0.5 * d2 * dxf)
    direct = F.gelu(xf + dxf, approximate=approximate) - F.gelu(
        xf, approximate=approximate
    )
    return torch.where(small, taylor, direct).to(dx.dtype)


def rmsnorm_delta(
    x: Tensor, dx: Tensor, weight: Tensor | None, *, eps: float = 1e-6
) -> tuple[Tensor, Tensor]:
    """Return (y_ref, dy) for RMSNorm along the last dim without cancellation."""
    xf, dxf = _promote(x), _promote(dx)
    v = (xf * xf).mean(dim=-1, keepdim=True) + eps
    dv = ((2.0 * xf + dxf) * dxf).mean(dim=-1, keepdim=True)
    vp = (v + dv).clamp_min(eps)
    s = torch.sqrt(v)
    sp = torch.sqrt(vp)
    r = 1.0 / s
    dr = -dv / (s * sp * (s + sp))
    y_ref = xf * r
    dy = dxf * r + (xf + dxf) * dr
    if weight is not None:
        wf = weight.to(xf.dtype)
        y_ref = y_ref * wf
        dy = dy * wf
    return y_ref, dy


def rmsnorm_gated_delta(
    y: Tensor,
    dy: Tensor,
    z: Tensor,
    dz: Tensor,
    weight: Tensor | None,
    *,
    eps: float = 1e-5,
    norm_before_gate: bool = True,
) -> tuple[Tensor, Tensor]:
    """Return (out_ref, dout) for RMSNormGated(y, z) without cancellation."""
    zf = _promote(z)
    g = F.silu(zf)
    dg = silu_delta(z, dz).to(g.dtype)
    if norm_before_gate:
        yn, dyn = rmsnorm_delta(y, dy, weight, eps=eps)
        return yn * g, dyn * g + (yn + dyn) * dg
    yf, dyf = _promote(y), _promote(dy)
    yg = yf * g
    dyg = dyf * g + (yf + dyf) * dg
    return rmsnorm_delta(yg, dyg, weight, eps=eps)


def _layernorm_delta(
    x: Tensor,
    dx: Tensor,
    weight: Tensor | None,
    bias: Tensor | None,
    *,
    eps: float = 1e-5,
) -> tuple[Tensor, Tensor]:
    xf, dxf = _promote(x), _promote(dx)
    xc = xf - xf.mean(dim=-1, keepdim=True)
    dxc = dxf - dxf.mean(dim=-1, keepdim=True)
    y_ref, dy = rmsnorm_delta(xc, dxc, weight, eps=eps)
    if bias is not None:
        y_ref = y_ref + bias.to(xf.dtype)
    return y_ref, dy


def _unwrap_layer(mod: Any) -> Any:
    """Unwrap baskerville Norm/Activation wrappers and 1-element Sequentials."""
    cur = mod
    for _ in range(4):
        if isinstance(cur, nn.Sequential) and len(cur) == 1:
            cur = cur[0]
        elif isinstance(getattr(cur, "layer", None), nn.Module):
            cur = cur.layer
        elif getattr(cur, "layers", None) is not None:
            # Species-specific Norm.layers ModuleList cannot be unwrapped without di.
            break
        else:
            break
    return cur


def _extract_norm_eps(norm_mod: Any, default: float = 1e-6) -> float:
    for candidate in (norm_mod, _unwrap_layer(norm_mod)):
        for attr in ("eps", "variance_epsilon"):
            val = getattr(candidate, attr, None)
            if val is not None:
                return float(val)
    return default


def _apply_norm_delta(
    norm_mod: Any, x: Tensor, dx: Tensor, *, channel_last: bool
) -> Tensor:
    """Compute norm(x + dx) - norm(x) with explicit norm-type and layout checks."""
    if getattr(norm_mod, "layers", None) is not None:
        raise ValueError(
            f"Species-specific norm {type(norm_mod).__name__} is unsupported in ExactDeltaHydra."
        )
    mod = _unwrap_layer(norm_mod)
    mod_name = type(mod).__name__
    if mod_name == "CondBatchNorm1d":
        raise ValueError(
            "CondBatchNorm1d is unsupported in ExactDeltaHydra (requires species index)."
        )
    if isinstance(mod, nn.Identity):
        return _promote(dx)
    if isinstance(mod, nn.LayerNorm):
        if not channel_last:
            raise ValueError(
                f"LayerNorm delta requires channel_last=True, got False for {tuple(x.shape)}."
            )
        if (
            len(mod.normalized_shape) != 1
            or int(x.shape[-1]) != mod.normalized_shape[0]
        ):
            raise ValueError(
                f"LayerNorm normalized_shape={mod.normalized_shape} incompatible with {tuple(x.shape)}."
            )
        _, dy = _layernorm_delta(x, dx, mod.weight, mod.bias, eps=float(mod.eps))
        return dy
    if isinstance(mod, (nn.BatchNorm1d, nn.SyncBatchNorm)):
        if channel_last:
            raise ValueError(
                f"{mod_name} delta requires channel_last=False, got True for {tuple(x.shape)}."
            )
        if x.ndim != 3 or int(x.shape[1]) != int(mod.num_features):
            raise ValueError(
                f"{mod_name}(num_features={mod.num_features}) incompatible with {tuple(x.shape)}."
            )
        if mod.training or mod.running_var is None:
            raise ValueError(
                f"{mod_name} delta requires eval mode with running_var initialized."
            )
        inv_std = torch.rsqrt(mod.running_var.float() + float(mod.eps))
        scale = inv_std if mod.weight is None else mod.weight.float() * inv_std
        return dx.float() * scale.view(1, -1, 1)
    if isinstance(mod, nn.RMSNorm) or "rms" in mod_name.lower():
        if not channel_last:
            raise ValueError(
                f"{mod_name} delta requires channel_last=True, got False for {tuple(x.shape)}."
            )
        if getattr(mod, "bias", None) is not None:
            raise ValueError(f"Unexpected bias parameter on {mod_name}.")
        weight = getattr(mod, "weight", None)
        if weight is not None and (
            weight.ndim != 1 or int(weight.shape[0]) != int(x.shape[-1])
        ):
            raise ValueError(
                f"{mod_name} weight shape {tuple(weight.shape)} incompatible with last dim {x.shape[-1]}."
            )
        norm_shape = getattr(mod, "normalized_shape", None)
        if norm_shape is not None and tuple(int(v) for v in norm_shape) != (
            int(x.shape[-1]),
        ):
            raise ValueError(
                f"{mod_name} normalized_shape={norm_shape} incompatible with {tuple(x.shape)}."
            )
        _, dy = rmsnorm_delta(x, dx, weight, eps=_extract_norm_eps(mod, default=1e-6))
        return dy
    raise ValueError(
        f"Unsupported norm module in ExactDeltaHydra: {type(norm_mod).__name__} "
        f"(unwrapped: {mod_name}, channel_last={channel_last})."
    )


def _get_scan_fn(device: torch.device):
    if device.type == "cuda":
        layers._import_mamba()
        return layers._mamba_kernel(layers.mamba_chunk_scan_combined)
    return layers.chunk_scan_torch


def _unwrap_model(model: nn.Module) -> nn.Module:
    return getattr(model, "_orig_mod", model)


def _resolve_compute_dtype(
    device: str | torch.device, compute_dtype: torch.dtype | None
) -> torch.dtype:
    if compute_dtype is not None:
        if compute_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(
                f"ExactDeltaHydra compute_dtype must be bfloat16 or float32, got {compute_dtype}."
            )
        return compute_dtype
    if torch.device(device).type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def _extract_final_head(backbone: nn.Module, hi: int) -> blocks.Final:
    if not isinstance(hi, int) or isinstance(hi, bool):
        raise ValueError(f"ExactDeltaHydra requires an integer head index, got {hi!r}.")
    heads_cov = getattr(backbone, "heads_cov", None)
    if heads_cov is None or not (0 <= hi < len(heads_cov)) or heads_cov[hi] is None:
        raise ValueError(f"ExactDeltaHydra: coverage head {hi} is missing.")
    head = heads_cov[hi]
    if isinstance(head, nn.Sequential):
        if len(head) != 1:
            raise ValueError(
                f"ExactDeltaHydra requires a single Final coverage head, got {len(head)} blocks."
            )
        head = head[0]
    if not isinstance(head, blocks.Final):
        raise ValueError(
            f"ExactDeltaHydra requires blocks.Final coverage head, got {type(head).__name__}."
        )
    out_act = _unwrap_layer(head.output_act)
    if not isinstance(out_act, (nn.Softplus, nn.Identity, nn.Sigmoid)):
        raise ValueError(
            f"ExactDeltaHydra supports Softplus, Sigmoid, or Identity head output_act; "
            f"got {type(out_act).__name__}."
        )
    return head


_LOCAL_STEM_TYPES = (
    blocks.ConvDNA,
    blocks.ConvBlock,
    blocks.ConvTower,
    blocks.MBConvBlock,
    layers.SpeciesEmbedding,
)


def _validate_backbone(backbone: nn.Module, hi: int = 0) -> None:
    if backbone.training:
        raise ValueError("ExactDeltaHydra requires model in eval mode.")
    if int(getattr(backbone, "output_crop_bp", 0)) != 0:
        raise ValueError(
            f"ExactDeltaHydra does not support output cropping (output_crop_bp={backbone.output_crop_bp})."
        )
    trunk = getattr(backbone, "trunk", None)
    trunk_def = getattr(backbone, "trunk_def", None)
    if not trunk or trunk_def is None or len(trunk) != len(trunk_def):
        raise ValueError(
            "ExactDeltaHydra requires a SeqNNMod with trunk and trunk_def."
        )
    if not isinstance(trunk[-1], blocks.HydraTower):
        raise ValueError(
            f"ExactDeltaHydra requires trunk[-1] to be HydraTower, got {type(trunk[-1]).__name__}."
        )
    for block in trunk[:-1]:
        if not isinstance(block, _LOCAL_STEM_TYPES):
            raise ValueError(
                f"ExactDeltaHydra requires a local convolutional stem, got {type(block).__name__}."
            )
    for bi, block in enumerate(trunk[-1].blocks):
        if not isinstance(block, blocks.HydraBlock):
            raise ValueError(
                f"Expected HydraBlock at HydraTower[{bi}], got {type(block).__name__}."
            )
        hydra = block.hydra
        if not isinstance(hydra, layers.Hydra):
            raise ValueError(
                f"ExactDeltaHydra supports Hydra (Mamba-2) only; got {type(hydra).__name__} "
                f"at HydraTower[{bi}]."
            )
        if hydra.d_state != 1 or hydra.ngroups != 1:
            raise ValueError(
                f"ExactDeltaHydra requires d_state=1 and ngroups=1; got "
                f"d_state={hydra.d_state}, ngroups={hydra.ngroups} at HydraTower[{bi}]."
            )
        if hydra.learnable_init_states:
            raise ValueError(
                f"ExactDeltaHydra does not support learnable_init_states at HydraTower[{bi}]."
            )
        if hydra.dt_limit != (0.0, float("inf")):
            raise ValueError(
                f"ExactDeltaHydra requires unbounded dt_limit=(0.0, inf); got "
                f"{hydra.dt_limit} at HydraTower[{bi}]."
            )
        if not isinstance(_unwrap_layer(hydra.act), (nn.SiLU, nn.GELU)):
            raise ValueError(
                f"ExactDeltaHydra supports SiLU/GELU Hydra act; got "
                f"{type(_unwrap_layer(hydra.act)).__name__} at HydraTower[{bi}]."
            )
        if getattr(hydra.norm, "group_size", None) is not None:
            raise ValueError(
                f"ExactDeltaHydra does not support grouped RMSNorm at HydraTower[{bi}]."
            )
    _extract_final_head(backbone, hi)


def _stem_pad_bins(backbone: nn.Module) -> int:
    """Conservatively bound the stem half-receptive-field in output bins."""
    stride = 1
    rf_bp = 0
    for block in backbone.trunk[:-1]:
        for mod in block.modules():
            if isinstance(mod, nn.Conv1d):
                half_width = ((mod.kernel_size[0] - 1) * mod.dilation[0] + 1) // 2
                rf_bp += half_width * stride
                stride *= mod.stride[0]
            elif isinstance(mod, nn.MaxPool1d):
                rf_bp += (mod.kernel_size - 1) * stride
                stride *= mod.stride
    return max(4, math.ceil(rf_bp / stride) + 2)


def _run_stem_fp32(backbone: nn.Module, x: Tensor, norm_idx: int) -> Tensor:
    h = x.float()
    for bi, block in enumerate(backbone.trunk[:-1]):
        flags = blocks.name_flag[backbone.trunk_def[bi]["name"]]
        if blocks.SPECIES_ARG_FLAG in flags and blocks.CONV_RET_FLAG in flags:
            h, _ = block(h, norm_idx)
        elif blocks.SPECIES_ARG_FLAG in flags:
            h = block(h, norm_idx)
        else:
            h = block(h)
    return h.float()


def _shift_right_one(x: Tensor) -> Tensor:
    return torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)


def _hydra_act_delta(act_mod: nn.Module, x_ref: Tensor, dx: Tensor) -> Tensor:
    inner = _unwrap_layer(act_mod)
    if isinstance(inner, nn.SiLU):
        return silu_delta(x_ref, dx)
    if isinstance(inner, nn.GELU):
        return gelu_delta(x_ref, dx, approximate=inner.approximate)
    raise ValueError(f"Unsupported Hydra activation: {type(inner).__name__}.")


@dataclass(slots=True)
class BlockRefCache:
    h_in: Tensor
    z_ref: Tensor
    xbc_pre_ref: Tensor
    x_bi_ref: Tensor
    dt_bi_ref: Tensor
    dt_pre_bi_ref: Tensor
    b_bi_ref: Tensor
    c_bi_ref: Tensor
    h_ssm_ref: Tensor
    d_scale_ref: Tensor
    y_pre_norm_ref: Tensor


@dataclass(slots=True)
class WindowRefCache:
    h_stem_ref: Tensor
    blocks: tuple[BlockRefCache, ...] | None
    h_last_ref: Tensor
    h_head_norm_ref: Tensor
    head_logits_ref: Tensor
    cov_ref: Tensor
    hi: int
    di: int


def _cache_hydra_block_ref(
    block: blocks.HydraBlock, h_in: Tensor
) -> tuple[BlockRefCache, Tensor]:
    scan_fn = _get_scan_fn(h_in.device)
    hydra = block.hydra
    z_ref, xbc_raw, dt_raw = hydra.split_projections(hydra.in_proj(block.norm(h_in)))
    dt_pre_bi = dt_raw + hydra.dt_bias
    dt_bi = F.softplus(dt_pre_bi)
    xbc_pre = hydra.conv1d(xbc_raw.transpose(1, 2)).transpose(1, 2)
    x_og, x_bi, b_bi, c_bi = hydra.split_xbc(hydra.act(xbc_pre))
    b_bi, c_bi = b_bi.contiguous(), c_bi.contiguous()
    a_vec = -torch.exp(hydra.A_log.float())
    ones_c = torch.ones_like(b_bi)
    # With d_state=1, C=1 yields the exact hidden state h_t directly.
    h_ssm = scan_fn(
        x_bi.contiguous(),
        dt_bi.contiguous(),
        a_vec,
        b_bi,
        ones_c,
        chunk_size=int(hydra.chunk_size),
    ).float()
    y_bi = (h_ssm * c_bi).flatten(2)
    y_bi_shift = _shift_right_one(y_bi)
    y_fw = y_bi_shift[:1]
    y_bw = torch.flip(y_bi_shift[1:], (1,))
    d_scale = F.linear(x_og, hydra.fc_D.weight.float(), hydra.D.float())
    y_pre_norm = y_fw + y_bw + x_og * d_scale.repeat_interleave(hydra.headdim, dim=-1)
    out = hydra.out_proj(hydra.norm(y_pre_norm, z_ref))
    if block.gamma is not None:
        out = out * block.gamma.float()
    cache = BlockRefCache(
        h_in=h_in,
        z_ref=z_ref.contiguous(),  # release the rest of the input projection
        xbc_pre_ref=xbc_pre,
        x_bi_ref=x_bi,
        dt_bi_ref=dt_bi,
        dt_pre_bi_ref=dt_pre_bi,
        b_bi_ref=b_bi,
        c_bi_ref=c_bi,
        h_ssm_ref=h_ssm,
        d_scale_ref=d_scale,
        y_pre_norm_ref=y_pre_norm,
    )
    return cache, h_in + out


def _delta_scan(hydra, ref, dx, db, dc, ddt_pre, compute_dtype):
    """Broadcast one reference across K alternates within each scan direction."""
    dx, db, dc, ddt_pre = (t.unflatten(0, (2, -1)) for t in (dx, db, dc, ddt_pre))
    dt = ref.dt_bi_ref[:, None]
    ddt = softplus_delta(ref.dt_pre_bi_ref[:, None], ddt_pre)
    dt_alt = (dt + ddt).clamp_min(1e-7)
    a_vec = -torch.exp(hydra.A_log.float())
    da = exp_decay_delta(dt, ddt, dt_alt, a_vec)

    x_alt = ref.x_bi_ref[:, None] + dx
    b = ref.b_bi_ref[:, None]
    h_prev = _shift_right_one(ref.h_ssm_ref)[:, None]
    source = (
        da.unsqueeze(-1) * h_prev
        + ddt.unsqueeze(-1) * ((b + db) * x_alt)
        + dt.unsqueeze(-1) * (db * x_alt + b * dx)
    )
    # The scan multiplies its input by dt, so divide out that factor.
    scan_x = (source / dt_alt.unsqueeze(-1)).flatten(0, 1).to(compute_dtype)
    ones = torch.ones_like(db.flatten(0, 1), dtype=compute_dtype)
    dh = (
        _get_scan_fn(dx.device)(
            scan_x.contiguous(),
            dt_alt.flatten(0, 1).to(compute_dtype).contiguous(),
            a_vec,
            ones,
            ones,
            chunk_size=hydra.chunk_size,
        )
        .float()
        .unflatten(0, (2, -1))
    )
    dy = dc * ref.h_ssm_ref[:, None] + (ref.c_bi_ref[:, None] + dc) * dh
    dy = _shift_right_one(dy.flatten(0, 1).flatten(2))
    fw, bw = dy.chunk(2)
    return fw + bw.flip(1)


def _delta_hydra_block_forward(
    block: blocks.HydraBlock,
    dh_in: Tensor,
    ref: BlockRefCache,
    *,
    compute_dtype: torch.dtype,
) -> Tensor:
    hydra = block.hydra
    du = _apply_norm_delta(block.norm, ref.h_in, dh_in, channel_last=True)
    dzxbcdt = F.linear(
        du.to(compute_dtype), hydra.in_proj.weight.to(compute_dtype)
    ).float()
    dz, dxbc_raw, ddt_pre = hydra.split_projections(dzxbcdt)
    conv = hydra.conv1d
    dxbc_pre = (
        F.conv1d(
            dxbc_raw.transpose(1, 2).to(compute_dtype),
            conv.weight.to(compute_dtype),
            padding=conv.padding,
            groups=conv.groups,
        )
        .transpose(1, 2)
        .float()
    )
    dxbc = _hydra_act_delta(hydra.act, ref.xbc_pre_ref, dxbc_pre)
    dx_og, dx, db, dc = hydra.split_xbc(dxbc)
    dy = _delta_scan(hydra, ref, dx, db, dc, ddt_pre, compute_dtype)

    x_og = ref.x_bi_ref[:1].flatten(2)
    dd_scale = F.linear(dx_og, hydra.fc_D.weight)
    dy_diag = dx_og * ref.d_scale_ref.repeat_interleave(hydra.headdim, dim=-1) + (
        x_og + dx_og
    ) * dd_scale.repeat_interleave(hydra.headdim, dim=-1)
    dy_pre_norm = dy + dy_diag

    eps_g = _extract_norm_eps(hydra.norm, default=1e-5)
    norm_before = bool(getattr(hydra.norm, "norm_before_gate", True))
    w_g = hydra.norm.weight.float() if hydra.norm.weight is not None else None
    _, dy_norm = rmsnorm_gated_delta(
        ref.y_pre_norm_ref,
        dy_pre_norm,
        ref.z_ref,
        dz,
        w_g,
        eps=eps_g,
        norm_before_gate=norm_before,
    )
    dout = F.linear(
        dy_norm.to(compute_dtype), hydra.out_proj.weight.to(compute_dtype), bias=None
    ).float()
    if block.gamma is not None:
        dout = dout * block.gamma.float()
    return dh_in + dout


def _cache_head_ref(
    final_head: blocks.Final, h_last: Tensor, output_slice: Tensor | None
) -> tuple[Tensor, Tensor, Tensor]:
    w = final_head.conv.weight.float()
    b = final_head.conv.bias.float() if final_head.conv.bias is not None else None
    if output_slice is not None:
        w = w[output_slice]
        if b is not None:
            b = b[output_slice]
    h_norm = final_head.norm(h_last).float()
    h_act = final_head.act(h_norm).float()
    logits = F.conv1d(h_act, w, b)
    cov = final_head.output_act(logits).float()
    return h_norm, logits, cov


def _delta_head_forward(
    final_head: blocks.Final,
    dh_last: Tensor,
    ref: WindowRefCache,
    output_slice: Tensor | None,
    *,
    compute_dtype: torch.dtype,
    target_bins: Tensor | None = None,
) -> Tensor:
    h_last_ref = ref.h_last_ref
    h_norm_ref = ref.h_head_norm_ref
    logits_ref = ref.head_logits_ref
    dh_in = dh_last
    if target_bins is not None:
        h_last_ref = h_last_ref.index_select(2, target_bins)
        h_norm_ref = h_norm_ref.index_select(2, target_bins)
        logits_ref = logits_ref.index_select(2, target_bins)
        dh_in = dh_in.index_select(2, target_bins)
    dh_norm = _apply_norm_delta(
        final_head.norm, h_last_ref, dh_in, channel_last=False
    ).float()
    act_mod = _unwrap_layer(final_head.act)
    if isinstance(act_mod, nn.GELU):
        dh_act = gelu_delta(h_norm_ref, dh_norm, approximate=act_mod.approximate)
    elif isinstance(act_mod, nn.SiLU):
        dh_act = silu_delta(h_norm_ref, dh_norm)
    elif isinstance(act_mod, nn.Identity):
        dh_act = dh_norm
    else:
        dh_act = act_mod(h_norm_ref + dh_norm) - act_mod(h_norm_ref)
    w = final_head.conv.weight
    if output_slice is not None:
        w = w[output_slice]
    dlogits = F.conv1d(dh_act.to(compute_dtype), w.to(compute_dtype), bias=None).float()
    out_act = _unwrap_layer(final_head.output_act)
    if isinstance(out_act, nn.Softplus):
        return softplus_delta(
            logits_ref,
            dlogits,
            beta=float(out_act.beta),
            threshold=float(out_act.threshold),
        ).float()
    if isinstance(out_act, nn.Sigmoid):
        return sigmoid_delta(logits_ref, dlogits).float()
    return dlogits


def validate_delta_hydra_options(
    *,
    mix_dtype: torch.dtype,
    allow_tf32: bool,
    delta_batch_size: int,
    gene_stats: Sequence[str] = (),
) -> None:
    """Validate CLI options for --delta_hydra, raising ValueError on conflicts."""
    if allow_tf32:
        raise ValueError(
            "--delta_hydra requires strict IEEE float32 for the reference pass; "
            "cannot combine with --allow_tf32."
        )
    if mix_dtype == torch.float16:
        raise ValueError("--delta_hydra does not support --mix_dtype float16.")
    if delta_batch_size < 1:
        raise ValueError(f"--delta_batch_size must be >= 1, got {delta_batch_size}.")
    if gene_stats:
        raise ValueError(
            f"--delta_hydra does not support gene/ head stats ({list(gene_stats)})."
        )


class ExactDeltaHydra(nn.Module):
    """Dual-stream (h_ref, Δh) wrapper around a SeqNN or SeqNNMod Hydra backbone."""

    def __init__(
        self,
        backbone: Any,
        *,
        hi: int = 0,
        compute_dtype: torch.dtype | None = None,
        local_patch_bp: int = 4096,
        require_strict_ieee_ref: bool = True,
    ):
        super().__init__()
        raw = backbone.model if hasattr(backbone, "model") else backbone
        self.backbone: nn.Module = _unwrap_model(raw)
        first_param = next(self.backbone.parameters(), None)
        device = first_param.device if first_param is not None else torch.device("cpu")
        self.compute_dtype = _resolve_compute_dtype(device, compute_dtype)
        self.local_patch_bp = int(local_patch_bp)
        self.require_strict_ieee_ref = bool(require_strict_ieee_ref)
        _validate_backbone(self.backbone, hi=hi)
        self.stem_stride = int(self.backbone.output_stride)
        self.pad_bins = _stem_pad_bins(self.backbone)

    @torch.no_grad()
    def cache_reference(
        self,
        x_ref: Tensor,
        hi: int = 0,
        di: int | None = None,
        *,
        cache_blocks: bool = True,
    ) -> WindowRefCache:
        """Cache strict IEEE FP32 reference intermediates for one window (1, 4, L)."""
        if x_ref.ndim != 3 or x_ref.shape[0] != 1:
            raise ValueError(
                f"cache_reference expects shape (1, 4, L), got {tuple(x_ref.shape)}."
            )
        _validate_backbone(self.backbone, hi=hi)
        if self.require_strict_ieee_ref and x_ref.is_cuda:
            assert_strict_ieee_fp32("ExactDeltaHydra.cache_reference")
        norm_idx = hi if di is None else di
        with torch.autocast(device_type=x_ref.device.type, enabled=False):
            h_stem = _run_stem_fp32(self.backbone, x_ref, norm_idx)
            h_seq = h_stem.transpose(1, 2)
            block_caches: list[BlockRefCache] = []
            for block in self.backbone.trunk[-1].blocks:
                bcache, h_seq = _cache_hydra_block_ref(block, h_seq)
                if cache_blocks:
                    block_caches.append(bcache)
                del bcache
            h_last = h_seq.transpose(1, 2)
            final_head = _extract_final_head(self.backbone, hi)
            h_norm, logits, cov = _cache_head_ref(
                final_head, h_last, self.backbone.output_slice
            )
        return WindowRefCache(
            h_stem_ref=h_stem,
            blocks=tuple(block_caches) if cache_blocks else None,
            h_last_ref=h_last,
            h_head_norm_ref=h_norm,
            head_logits_ref=logits,
            cov_ref=cov,
            hi=hi,
            di=norm_idx,
        )

    @torch.no_grad()
    def compute_stem_delta(
        self,
        x_ref: Tensor,
        x_alts: Tensor,
        ref: WindowRefCache,
        *,
        rel_bps: Sequence[int | None] | None = None,
        di: int | None = None,
    ) -> Tensor:
        """Compute FP32 stem delta (K, C, L_bins) via local patches or full-window subtraction."""
        if x_ref.ndim != 3 or x_ref.shape[0] != 1:
            raise ValueError(
                f"compute_stem_delta expects x_ref shape (1, 4, L), got {tuple(x_ref.shape)}."
            )
        if x_alts.ndim != 3 or x_alts.shape[1:] != x_ref.shape[1:]:
            raise ValueError(
                f"compute_stem_delta expects x_alts shape (K, {x_ref.shape[1]}, {x_ref.shape[2]}), "
                f"got {tuple(x_alts.shape)}."
            )
        if rel_bps is not None and len(rel_bps) != x_alts.shape[0]:
            raise ValueError(
                f"rel_bps length ({len(rel_bps)}) must match x_alts batch ({x_alts.shape[0]})."
            )
        if self.require_strict_ieee_ref and x_ref.is_cuda:
            assert_strict_ieee_fp32("ExactDeltaHydra.compute_stem_delta")
        norm_idx = ref.di if di is None else di
        stride = self.stem_stride
        seq_len = int(x_ref.shape[-1])
        total_bins = int(ref.h_stem_ref.shape[-1])
        k_alts = int(x_alts.shape[0])

        min_patch_bp = (4 * self.pad_bins + 2) * stride
        desired_patch_bp = max(self.local_patch_bp, min_patch_bp)
        patch_bp = min(seq_len, ((desired_patch_bp + stride - 1) // stride) * stride)

        with torch.autocast(device_type=x_ref.device.type, enabled=False):
            if rel_bps is None or patch_bp >= seq_len or seq_len % stride != 0:
                return _run_stem_fp32(self.backbone, x_alts, norm_idx) - ref.h_stem_ref

            local_items: list[tuple[int, int]] = []
            full_indices: list[int] = []
            for i, bp in enumerate(rel_bps):
                if bp is not None and 0 <= bp < seq_len:
                    local_items.append((i, int(bp)))
                else:
                    full_indices.append(i)

            dh_stem = x_alts.new_zeros(
                (k_alts, int(ref.h_stem_ref.shape[1]), total_bins), dtype=torch.float32
            )
            if local_items:
                patch_bins = patch_bp // stride
                half = patch_bp // 2
                ref_patches: list[Tensor] = []
                alt_patches: list[Tensor] = []
                spans: list[tuple[int, int, int]] = []
                for i, rel_bp in local_items:
                    start_bp = ((rel_bp - half) // stride) * stride
                    start_bp = max(0, min(seq_len - patch_bp, start_bp))
                    end_bp = start_bp + patch_bp
                    ref_patches.append(x_ref[:, :, start_bp:end_bp])
                    alt_patches.append(x_alts[i : i + 1, :, start_bp:end_bp])
                    spans.append((i, start_bp, end_bp))
                pair = torch.cat(ref_patches + alt_patches, dim=0)
                both = _run_stem_fp32(self.backbone, pair, norm_idx)
                hr, ha = both.chunk(2, dim=0)
                diff = ha - hr
                for j, (i, start_bp, end_bp) in enumerate(spans):
                    left_trim = 0 if start_bp == 0 else self.pad_bins
                    right_trim = 0 if end_bp == seq_len else self.pad_bins
                    start_bin = start_bp // stride + left_trim
                    end_bin = end_bp // stride - right_trim
                    dh_stem[i, :, start_bin:end_bin] = diff[
                        j, :, left_trim : patch_bins - right_trim
                    ]
            if full_indices:
                idx_t = torch.tensor(
                    full_indices, device=x_alts.device, dtype=torch.long
                )
                dh_stem[idx_t] = (
                    _run_stem_fp32(
                        self.backbone, x_alts.index_select(0, idx_t), norm_idx
                    )
                    - ref.h_stem_ref
                )
            return dh_stem

    @torch.no_grad()
    def forward_trunk_from_cache(self, dh_stem: Tensor, ref: WindowRefCache) -> Tensor:
        """Propagate Δh through the HydraTower trunk, returning (K, C, L_bins)."""
        with torch.autocast(device_type=dh_stem.device.type, enabled=False):
            dh = dh_stem.transpose(1, 2).float()
            h = ref.h_stem_ref.transpose(1, 2)
            for i, block in enumerate(self.backbone.trunk[-1].blocks):
                if ref.blocks is None:
                    bcache, h = _cache_hydra_block_ref(block, h)
                else:
                    bcache = ref.blocks[i]
                dh = _delta_hydra_block_forward(
                    block, dh, bcache, compute_dtype=self.compute_dtype
                )
                del bcache
            return dh.transpose(1, 2)

    @torch.no_grad()
    def forward_head_from_cache(
        self,
        dh_last: Tensor,
        ref: WindowRefCache,
        hi: int | None = None,
        *,
        target_bins: Tensor | None = None,
    ) -> Tensor:
        """Project trunk Δh through the Final coverage head, returning FP32 Δcov."""
        if hi is not None and hi != ref.hi:
            raise ValueError(
                f"forward_head_from_cache head hi={hi} does not match cached ref.hi={ref.hi}."
            )
        head_idx = ref.hi if hi is None else hi
        final_head = _extract_final_head(self.backbone, head_idx)
        with torch.autocast(device_type=dh_last.device.type, enabled=False):
            return _delta_head_forward(
                final_head,
                dh_last,
                ref,
                self.backbone.output_slice,
                compute_dtype=self.compute_dtype,
                target_bins=target_bins,
            )

    @torch.no_grad()
    def forward_from_cache(
        self,
        dh_stem: Tensor,
        ref: WindowRefCache,
        hi: int | None = None,
        *,
        target_bins: Tensor | None = None,
    ) -> Tensor:
        """Propagate stem Δh through trunk and Final head, returning FP32 Δcov."""
        dh_last = self.forward_trunk_from_cache(dh_stem, ref)
        return self.forward_head_from_cache(
            dh_last, ref, hi=hi, target_bins=target_bins
        )

    @torch.no_grad()
    def forward_delta(
        self,
        x_ref: Tensor,
        x_alts: Tensor,
        ref: WindowRefCache,
        *,
        rel_bps: Sequence[int | None] | None = None,
        hi: int | None = None,
        di: int | None = None,
        target_bins: Tensor | None = None,
    ) -> Tensor:
        """Compute exact FP32 Δcov (K, T_sliced, M) for alts sharing ref."""
        dh_stem = self.compute_stem_delta(x_ref, x_alts, ref, rel_bps=rel_bps, di=di)
        return self.forward_from_cache(dh_stem, ref, hi=hi, target_bins=target_bins)

    def prepare_window(
        self,
        seqnn_model: Any,
        x_ref: Tensor,
        head: int = 0,
        shifts: Sequence[int] = (0,),
        *,
        targets_df: Any = None,
        slice_from_flanks: bool = False,
    ) -> "DeltaWindow":
        """Cache reference state across shifts and RC for a single genomic window."""
        return DeltaWindow(
            self,
            seqnn_model,
            x_ref,
            head=head,
            shifts=shifts,
            targets_df=targets_df,
            slice_from_flanks=slice_from_flanks,
        )


class DeltaWindow:
    """Cached reference window supporting batched trunk and 1-alt-at-a-time head scoring."""

    def __init__(
        self,
        delta_model: ExactDeltaHydra,
        seqnn_model: Any,
        x_ref: Tensor,
        head: int = 0,
        shifts: Sequence[int] = (0,),
        *,
        targets_df: Any = None,
        slice_from_flanks: bool = False,
    ):
        self.delta_model = delta_model
        self.seqnn_model = seqnn_model
        self.head = head
        self.di = getattr(seqnn_model, "model_di", None)
        self.shifts = tuple(shifts)
        self.targets_df = targets_df
        self.slice_from_flanks = slice_from_flanks
        self.ensemble_rc = bool(seqnn_model.ensemble_rc)
        self.strand_pair_hi = (
            seqnn_model._make_strand_pair(head) if self.ensemble_rc else None
        )
        self.seq_len = int(seqnn_model.seq_length)
        final_head = _extract_final_head(delta_model.backbone, head)
        self.clamp_nonneg = isinstance(
            _unwrap_layer(final_head.output_act), (nn.Softplus, nn.Sigmoid)
        )

        self._entries: list[
            tuple[int, Tensor, WindowRefCache, Tensor | None, WindowRefCache | None]
        ] = []
        shift_covs: list[Tensor] = []
        # For multiple shifts, recompute one block at a time from the cached stem.
        cache_blocks = len(self.shifts) == 1
        for shift in self.shifts:
            x_ref_fwd = self._extract_shift(x_ref, shift)
            fwd_cache = delta_model.cache_reference(
                x_ref_fwd, hi=head, di=self.di, cache_blocks=cache_blocks
            )
            x_ref_rc = None
            rc_cache = None
            if self.ensemble_rc:
                x_ref_rc = dna.torch_rc(x_ref_fwd)
                rc_cache = delta_model.cache_reference(
                    x_ref_rc, hi=head, di=self.di, cache_blocks=cache_blocks
                )
            self._entries.append((shift, x_ref_fwd, fwd_cache, x_ref_rc, rc_cache))
            shift_covs.append(
                self._combine_rc(
                    fwd_cache.cov_ref,
                    rc_cache.cov_ref if rc_cache is not None else None,
                )
            )

        if self.slice_from_flanks:
            self.ref_cov: list[Tensor] | Tensor = [
                # Without RC, c aliases cov_ref and untransform can write in place.
                self._untransform((c if self.ensemble_rc else c.clone()).squeeze(0))
                for c in shift_covs
            ]
        else:
            cov_avg = torch.stack(shift_covs).mean(0).squeeze(0)
            self.ref_cov = self._untransform(cov_avg)

    def _extract_shift(self, x: Tensor, shift: int) -> Tensor:
        if self.slice_from_flanks:
            flank, odd = divmod(int(x.shape[-1]) - self.seq_len, 2)
            assert not odd and flank >= abs(shift), "flanks must cover shifts"
            return x[..., flank - shift : flank - shift + self.seq_len]
        return dna.torch_shift(x, shift)

    def _combine_rc(self, cov_fwd: Tensor, cov_rc: Tensor | None) -> Tensor:
        if cov_rc is None:
            return cov_fwd
        rc = torch.flip(cov_rc, [2])
        if self.strand_pair_hi is not None:
            rc = rc[:, self.strand_pair_hi, :]
        return 0.5 * (cov_fwd + rc)

    def _untransform(self, cov: Tensor) -> Tensor:
        if self.targets_df is None:
            return cov
        with torch.autocast(device_type=cov.device.type, enabled=False):
            return self.seqnn_model.untransform_fn(cov, self.targets_df)

    def _reconstruct(self, cov_ref: Tensor, dcov: Tensor) -> Tensor:
        cov = cov_ref + dcov
        return cov.clamp_min(0.0) if self.clamp_nonneg else cov

    @torch.no_grad()
    def iter_alt_covs(
        self, x_alts: Tensor, rel_bps: Sequence[int | None] | None = None
    ) -> Iterator[list[Tensor] | Tensor]:
        """Batch alts through the Hydra trunk, then yield head+untransform one alt at a time."""
        k_alts = int(x_alts.shape[0])
        if k_alts == 0:
            return
        trunk_outputs: list[
            tuple[WindowRefCache, Tensor, WindowRefCache | None, Tensor | None]
        ] = []
        for shift, x_ref_fwd, fwd_cache, x_ref_rc, rc_cache in self._entries:
            x_alt_fwd = self._extract_shift(x_alts, shift)
            fwd_bps = (
                None
                if rel_bps is None
                else [
                    bp + shift
                    if (bp is not None and 0 <= bp + shift < self.seq_len)
                    else None
                    for bp in rel_bps
                ]
            )
            dh_stem_fwd = self.delta_model.compute_stem_delta(
                x_ref_fwd, x_alt_fwd, fwd_cache, rel_bps=fwd_bps, di=self.di
            )
            dh_last_fwd = self.delta_model.forward_trunk_from_cache(
                dh_stem_fwd, fwd_cache
            )
            del dh_stem_fwd

            dh_last_rc = None
            if rc_cache is not None and x_ref_rc is not None:
                x_alt_rc = dna.torch_rc(x_alt_fwd)
                rc_bps = (
                    None
                    if fwd_bps is None
                    else [
                        self.seq_len - 1 - bp if bp is not None else None
                        for bp in fwd_bps
                    ]
                )
                dh_stem_rc = self.delta_model.compute_stem_delta(
                    x_ref_rc, x_alt_rc, rc_cache, rel_bps=rc_bps, di=self.di
                )
                dh_last_rc = self.delta_model.forward_trunk_from_cache(
                    dh_stem_rc, rc_cache
                )
                del dh_stem_rc
            trunk_outputs.append((fwd_cache, dh_last_fwd, rc_cache, dh_last_rc))

        for k in range(k_alts):
            shift_covs: list[Tensor] = []
            for fwd_cache, dh_last_fwd, rc_cache, dh_last_rc in trunk_outputs:
                dcov_fwd = self.delta_model.forward_head_from_cache(
                    dh_last_fwd[k : k + 1], fwd_cache, hi=self.head
                )
                cov_fwd = self._reconstruct(fwd_cache.cov_ref, dcov_fwd)
                cov_rc = None
                if rc_cache is not None and dh_last_rc is not None:
                    dcov_rc = self.delta_model.forward_head_from_cache(
                        dh_last_rc[k : k + 1], rc_cache, hi=self.head
                    )
                    cov_rc = self._reconstruct(rc_cache.cov_ref, dcov_rc)
                shift_covs.append(self._combine_rc(cov_fwd, cov_rc))
            if self.slice_from_flanks:
                yield [self._untransform(c.squeeze(0)) for c in shift_covs]
            else:
                yield self._untransform(torch.stack(shift_covs).mean(0).squeeze(0))

    def predict_alts(
        self, x_alts: Tensor, rel_bps: Sequence[int | None] | None = None
    ) -> list[list[Tensor] | Tensor]:
        """Materialize iter_alt_covs(x_alts, rel_bps) as a list."""
        return list(self.iter_alt_covs(x_alts, rel_bps=rel_bps))
