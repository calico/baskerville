"""Fused Triton piecewise-linear quantile-mapping op for QmapCrossTrackLoss."""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments
    triton = None
    tl = None
    HAS_TRITON = False


def qmap_apply_ref(x: torch.Tensor, xk: torch.Tensor, qk: torch.Tensor) -> torch.Tensor:
    """Reference piecewise-linear qmap over (T, N) with per-track knots (T, K)."""
    x = torch.clamp(x, xk[:, :1], xk[:, -1:]).contiguous()
    i1 = torch.searchsorted(xk, x).clamp(1, xk.shape[1] - 1)
    i0 = i1 - 1
    x0, x1 = xk.gather(1, i0), xk.gather(1, i1)
    q0, q1 = qk.gather(1, i0), qk.gather(1, i1)
    return q0 + (q1 - q0) / (x1 - x0) * (x - x0)


if HAS_TRITON:

    @triton.jit
    def _qmap_fwd_kernel(
        x_ptr,
        xk_ptr,
        qk_ptr,
        out_ptr,
        idx_ptr,
        N: tl.constexpr,
        K: tl.constexpr,
        STEPS: tl.constexpr,
        SAVE_IDX: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        t = tl.program_id(0)
        n_tile = tl.program_id(1)
        offs_n = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs_n < N

        xk_row = xk_ptr + t * K
        qk_row = qk_ptr + t * K
        x_min = tl.load(xk_row + 0)
        x_max = tl.load(xk_row + (K - 1))

        xv = tl.load(x_ptr + t * N + offs_n, mask=mask, other=x_min)
        in_range = (xv >= x_min) & (xv <= x_max)
        xc = tl.minimum(tl.maximum(xv, x_min), x_max)

        lo = tl.full((BLOCK_N,), 1, dtype=tl.int32)
        hi = tl.full((BLOCK_N,), K - 1, dtype=tl.int32)
        for _ in tl.static_range(STEPS):
            active = lo < hi
            mid = (lo + hi) >> 1
            xk_mid = tl.load(xk_row + mid)
            cond = xc <= xk_mid
            hi = tl.where(active & cond, mid, hi)
            lo = tl.where(active & (~cond), mid + 1, lo)

        i1 = lo
        i0 = i1 - 1
        x0 = tl.load(xk_row + i0)
        x1 = tl.load(xk_row + i1)
        q0 = tl.load(qk_row + i0)
        q1 = tl.load(qk_row + i1)
        slope = (q1 - q0) / (x1 - x0)
        out = q0 + slope * (xc - x0)
        tl.store(out_ptr + t * N + offs_n, out, mask=mask)
        if SAVE_IDX:
            # 255 marks out-of-range clamped entries (valid i0 is in [0, 254] for K <= 256).
            idx_u8 = tl.where(in_range, i0, 255).to(tl.uint8)
            tl.store(idx_ptr + t * N + offs_n, idx_u8, mask=mask)

    @triton.jit
    def _qmap_bwd_kernel(
        dy_ptr,
        idx_ptr,
        xk_ptr,
        qk_ptr,
        dx_ptr,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        t = tl.program_id(0)
        n_tile = tl.program_id(1)
        offs_n = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = offs_n < N

        xk_row = xk_ptr + t * K
        qk_row = qk_ptr + t * K
        dy = tl.load(dy_ptr + t * N + offs_n, mask=mask, other=0.0)
        idx_u8 = tl.load(idx_ptr + t * N + offs_n, mask=mask, other=255)
        valid = idx_u8 != 255
        i0 = tl.where(valid, idx_u8.to(tl.int32), 0)
        i1 = i0 + 1
        x0 = tl.load(xk_row + i0)
        x1 = tl.load(xk_row + i1)
        q0 = tl.load(qk_row + i0)
        q1 = tl.load(qk_row + i1)
        slope = tl.where(valid, (q1 - q0) / (x1 - x0), 0.0)
        tl.store(dx_ptr + t * N + offs_n, dy * slope, mask=mask)


@torch.library.custom_op("baskerville::qmap_apply_fwd", mutates_args=())
def _qmap_apply_fwd_op(
    x: torch.Tensor,
    xk: torch.Tensor,
    qk: torch.Tensor,
    save_idx: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    t_cnt, n_cnt = x.shape
    k_cnt = xk.shape[1]
    if not HAS_TRITON or not x.is_cuda or k_cnt > 256 or k_cnt < 2:
        return qmap_apply_ref(x, xk, qk), x.new_empty((0,), dtype=torch.uint8)
    out = torch.empty_like(x)
    idx = (
        torch.empty((t_cnt, n_cnt), device=x.device, dtype=torch.uint8)
        if save_idx
        else x.new_empty((0,), dtype=torch.uint8)
    )
    block_n = 1024
    steps = max(1, math.ceil(math.log2(k_cnt)))
    _qmap_fwd_kernel[(t_cnt, math.ceil(n_cnt / block_n))](
        x,
        xk,
        qk,
        out,
        idx,
        N=n_cnt,
        K=k_cnt,
        STEPS=steps,
        SAVE_IDX=save_idx,
        BLOCK_N=block_n,
        num_warps=8,
    )
    return out, idx


@_qmap_apply_fwd_op.register_fake
def _qmap_apply_fwd_fake(
    x: torch.Tensor,
    xk: torch.Tensor,
    qk: torch.Tensor,
    save_idx: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    k_cnt = xk.shape[1]
    if not HAS_TRITON or not x.is_cuda or k_cnt > 256 or k_cnt < 2 or not save_idx:
        return torch.empty_like(x), x.new_empty((0,), dtype=torch.uint8)
    return torch.empty_like(x), torch.empty(x.shape, device=x.device, dtype=torch.uint8)


@torch.library.custom_op("baskerville::qmap_apply_bwd", mutates_args=())
def _qmap_apply_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    xk: torch.Tensor,
    qk: torch.Tensor,
    idx: torch.Tensor,
) -> torch.Tensor:
    dy = dy.contiguous()
    if idx.numel() == 0 or not HAS_TRITON or not dy.is_cuda:
        with torch.inference_mode(False), torch.enable_grad():
            x_ = x.detach().clone().requires_grad_(True)
            return torch.autograd.grad(
                qmap_apply_ref(x_, xk, qk), x_, dy.detach().clone()
            )[0]
    t_cnt, n_cnt = dy.shape
    k_cnt = xk.shape[1]
    dx = torch.empty_like(dy)
    block_n = 1024
    _qmap_bwd_kernel[(t_cnt, math.ceil(n_cnt / block_n))](
        dy,
        idx,
        xk,
        qk,
        dx,
        N=n_cnt,
        K=k_cnt,
        BLOCK_N=block_n,
        num_warps=8,
    )
    return dx


@_qmap_apply_bwd_op.register_fake
def _qmap_apply_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    xk: torch.Tensor,
    qk: torch.Tensor,
    idx: torch.Tensor,
) -> torch.Tensor:
    return torch.empty_like(x)


def _qmap_setup_context(ctx, inputs, output):
    x, xk, qk, _ = inputs
    _, idx = output
    if idx.numel() > 0:
        ctx.save_for_backward(x.new_empty((0,)), xk, qk, idx)
    else:
        ctx.save_for_backward(x, xk, qk, idx)


def _qmap_backward(ctx, dy, _didx):
    x, xk, qk, idx = ctx.saved_tensors
    dx = _qmap_apply_bwd_op(dy, x, xk, qk, idx)
    return dx, None, None, None


_qmap_apply_fwd_op.register_autograd(
    _qmap_backward, setup_context=_qmap_setup_context
)


def qmap_apply_triton(
    x: torch.Tensor, xk: torch.Tensor, qk: torch.Tensor
) -> torch.Tensor:
    """Apply per-track piecewise-linear qmap using fused Triton kernel when on CUDA."""
    x = x.contiguous()
    xk = xk.contiguous()
    qk = qk.contiguous()
    save_idx = bool(torch.is_grad_enabled() and x.requires_grad)
    return _qmap_apply_fwd_op(x, xk, qk, save_idx)[0]
