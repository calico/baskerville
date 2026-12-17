"""Fused Triton bidirectional scalar (d_state=1, ngroups=1) EMA scan for Hydra."""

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


CHUNK_L = 32


def bi_ema_scan_ref(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    BC: torch.Tensor,
    d_term: torch.Tensor,
) -> torch.Tensor:
    """Exact fp32 PyTorch reference for Hydra with d_state=1, ngroups=1.

    Args:
        x: (B, L, H, P) input tensor.
        dt: (B, L, 2 * H) softplus-activated step sizes [dt_fw, dt_bw].
        A: (H,) negative float32 decay rates (-exp(A_log)).
        BC: (B, L, 4) scalar projections [B_fw, C_fw, B_bw, C_bw].
        d_term: (B, L, H) skip multiplier (fc_D(x) + D).
    """
    bsz, seqlen, nheads, headdim = x.shape
    x_f = x.float()
    dt_fw = dt[..., :nheads].float()
    dt_bw = dt[..., nheads:].float()
    A_f = A.float().view(1, nheads, 1)
    B_fw, C_fw, B_bw, C_bw = BC.float().unbind(dim=-1)

    y_fw = x_f.new_zeros((bsz, seqlen, nheads, headdim))
    s_fw = x_f.new_zeros((bsz, nheads, headdim))
    for t in range(seqlen):
        if t > 0:
            y_fw[:, t] = C_fw[:, t - 1].view(bsz, 1, 1) * s_fw
        alpha = torch.exp(A_f * dt_fw[:, t].unsqueeze(-1))
        u = (dt_fw[:, t] * B_fw[:, t].unsqueeze(-1)).unsqueeze(-1) * x_f[:, t]
        s_fw = alpha * s_fw + u

    y_bw = x_f.new_zeros((bsz, seqlen, nheads, headdim))
    s_bw = x_f.new_zeros((bsz, nheads, headdim))
    for t in range(seqlen - 1, -1, -1):
        if t < seqlen - 1:
            y_bw[:, t] = C_bw[:, t + 1].view(bsz, 1, 1) * s_bw
        alpha = torch.exp(A_f * dt_bw[:, t].unsqueeze(-1))
        u = (dt_bw[:, t] * B_bw[:, t].unsqueeze(-1)).unsqueeze(-1) * x_f[:, t]
        s_bw = alpha * s_bw + u

    out = y_fw + y_bw + d_term.float().unsqueeze(-1) * x_f
    return out.to(x.dtype)


if HAS_TRITON:

    @triton.jit
    def _affine_combine(a_left, u_left, a_right, u_right):
        return a_right * a_left, a_right * u_left + u_right

    @triton.jit
    def _bi_ema_fwd_stage1_kernel(
        x_ptr,
        dt_ptr,
        A_ptr,
        BC_ptr,
        ca_fw_ptr,
        cs_fw_ptr,
        ca_bw_ptr,
        cs_bw_ptr,
        L: tl.constexpr,
        H: tl.constexpr,
        P: tl.constexpr,
        nchunks: tl.constexpr,
        n_p_tiles: tl.constexpr,
        s_xb,
        s_xl,
        s_xh,
        s_dtb,
        s_dtl,
        s_bcb,
        s_bcl,
        CHUNK: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid_bhp = tl.program_id(0)
        c = tl.program_id(1)
        p_tile = pid_bhp % n_p_tiles
        bh = pid_bhp // n_p_tiles
        h = bh % H
        b = bh // H

        offs_k = tl.arange(0, CHUNK)
        offs_p = p_tile * BLOCK_P + tl.arange(0, BLOCK_P)
        t = c * CHUNK + offs_k
        t_mask = t < L
        p_mask = offs_p < P
        tp_mask = t_mask[:, None] & p_mask[None, :]
        A_h = tl.load(A_ptr + h).to(tl.float32)

        x_base = x_ptr + b * s_xb + h * s_xh
        dt_base = dt_ptr + b * s_dtb + h
        bc_base = BC_ptr + b * s_bcb

        x_tile = tl.load(
            x_base + t[:, None] * s_xl + offs_p[None, :], mask=tp_mask, other=0.0
        ).to(tl.float32)

        # Forward chunk summary via parallel associative_scan
        dt_f = tl.load(dt_base + t * s_dtl, mask=t_mask, other=0.0).to(tl.float32)
        B_f = tl.load(bc_base + t * s_bcl + 0, mask=t_mask, other=0.0).to(tl.float32)
        adt_f = tl.where(t_mask, A_h * dt_f, 0.0)
        a_f = tl.where(t_mask, tl.exp(adt_f), 1.0)
        u_f = (dt_f * B_f)[:, None] * x_tile
        _, sf_loc = tl.associative_scan(
            (tl.broadcast_to(a_f[:, None], (CHUNK, BLOCK_P)), u_f),
            axis=0,
            combine_fn=_affine_combine,
        )
        s_fw_end = tl.sum(
            tl.where((offs_k == CHUNK - 1)[:, None], sf_loc, 0.0), axis=0
        )

        # Backward chunk summary via reverse parallel associative_scan
        dt_b = tl.load(dt_base + t * s_dtl + H, mask=t_mask, other=0.0).to(tl.float32)
        B_b = tl.load(bc_base + t * s_bcl + 2, mask=t_mask, other=0.0).to(tl.float32)
        adt_b = tl.where(t_mask, A_h * dt_b, 0.0)
        a_b = tl.where(t_mask, tl.exp(adt_b), 1.0)
        u_b = (dt_b * B_b)[:, None] * x_tile
        _, sb_loc = tl.associative_scan(
            (tl.broadcast_to(a_b[:, None], (CHUNK, BLOCK_P)), u_b),
            axis=0,
            combine_fn=_affine_combine,
            reverse=True,
        )
        s_bw_end = tl.sum(tl.where((offs_k == 0)[:, None], sb_loc, 0.0), axis=0)

        cs_off = ((b * nchunks + c) * H + h) * P + offs_p
        tl.store(cs_fw_ptr + cs_off, s_fw_end, mask=p_mask)
        tl.store(cs_bw_ptr + cs_off, s_bw_end, mask=p_mask)
        if p_tile == 0:
            ca_off = (b * nchunks + c) * H + h
            tl.store(ca_fw_ptr + ca_off, tl.exp(tl.sum(adt_f, axis=0)))
            tl.store(ca_bw_ptr + ca_off, tl.exp(tl.sum(adt_b, axis=0)))

    @triton.jit
    def _bi_ema_stage2_kernel(
        ca_fw_ptr,
        cs_fw_ptr,
        init_fw_ptr,
        ca_bw_ptr,
        cs_bw_ptr,
        init_bw_ptr,
        H: tl.constexpr,
        P: tl.constexpr,
        nchunks: tl.constexpr,
        n_p_tiles: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid = tl.program_id(0)
        p_tile = pid % n_p_tiles
        bh = pid // n_p_tiles
        h = bh % H
        b = bh // H

        offs_p = p_tile * BLOCK_P + tl.arange(0, BLOCK_P)
        p_mask = offs_p < P

        run_fw = tl.zeros((BLOCK_P,), dtype=tl.float32)
        for c in range(nchunks):
            cs_off = ((b * nchunks + c) * H + h) * P + offs_p
            ca_off = (b * nchunks + c) * H + h
            tl.store(init_fw_ptr + cs_off, run_fw, mask=p_mask)
            a_c = tl.load(ca_fw_ptr + ca_off)
            s_c = tl.load(cs_fw_ptr + cs_off, mask=p_mask, other=0.0)
            run_fw = a_c * run_fw + s_c

        run_bw = tl.zeros((BLOCK_P,), dtype=tl.float32)
        for c_rev in range(nchunks):
            c = nchunks - 1 - c_rev
            cs_off = ((b * nchunks + c) * H + h) * P + offs_p
            ca_off = (b * nchunks + c) * H + h
            tl.store(init_bw_ptr + cs_off, run_bw, mask=p_mask)
            a_c = tl.load(ca_bw_ptr + ca_off)
            s_c = tl.load(cs_bw_ptr + cs_off, mask=p_mask, other=0.0)
            run_bw = a_c * run_bw + s_c

    @triton.jit
    def _bi_ema_fwd_stage3_kernel(
        x_ptr,
        dt_ptr,
        A_ptr,
        BC_ptr,
        d_ptr,
        init_fw_ptr,
        init_bw_ptr,
        y_ptr,
        L: tl.constexpr,
        H: tl.constexpr,
        P: tl.constexpr,
        nchunks: tl.constexpr,
        n_p_tiles: tl.constexpr,
        s_xb,
        s_xl,
        s_xh,
        s_dtb,
        s_dtl,
        s_bcb,
        s_bcl,
        s_db,
        s_dl,
        s_yb,
        s_yl,
        s_yh,
        CHUNK: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid_bhp = tl.program_id(0)
        c = tl.program_id(1)
        p_tile = pid_bhp % n_p_tiles
        bh = pid_bhp // n_p_tiles
        h = bh % H
        b = bh // H

        offs_k = tl.arange(0, CHUNK)
        offs_p = p_tile * BLOCK_P + tl.arange(0, BLOCK_P)
        t = c * CHUNK + offs_k
        t_m1 = t - 1
        t_p1 = t + 1
        t_mask = t < L
        p_mask = offs_p < P
        tp_mask = t_mask[:, None] & p_mask[None, :]
        A_h = tl.load(A_ptr + h).to(tl.float32)

        x_base = x_ptr + b * s_xb + h * s_xh
        y_base = y_ptr + b * s_yb + h * s_yh
        dt_base = dt_ptr + b * s_dtb + h
        bc_base = BC_ptr + b * s_bcb
        d_base = d_ptr + b * s_db + h
        cs_off = ((b * nchunks + c) * H + h) * P + offs_p

        x_tile = tl.load(
            x_base + t[:, None] * s_xl + offs_p[None, :], mask=tp_mask, other=0.0
        ).to(tl.float32)
        d_tile = tl.load(d_base + t * s_dl, mask=t_mask, other=0.0).to(tl.float32)
        y_acc = d_tile[:, None] * x_tile

        # Forward shifted output y_fw[t] = C_fw[t-1] * s_fw[t-1]
        init_fw = tl.load(init_fw_ptr + cs_off, mask=p_mask, other=0.0)
        tm1_valid = (t > 0) & (t_m1 < L)
        sh_f_mask = (offs_k > 0) & (t_m1 < L)
        C_prev = tl.load(bc_base + t_m1 * s_bcl + 1, mask=tm1_valid, other=0.0).to(
            tl.float32
        )
        dt_fm1 = tl.load(dt_base + t_m1 * s_dtl, mask=sh_f_mask, other=0.0).to(
            tl.float32
        )
        B_fm1 = tl.load(bc_base + t_m1 * s_bcl + 0, mask=sh_f_mask, other=0.0).to(
            tl.float32
        )
        x_m1 = tl.load(
            x_base + t_m1[:, None] * s_xl + offs_p[None, :],
            mask=sh_f_mask[:, None] & p_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        a_sh_f = tl.where(sh_f_mask, tl.exp(A_h * dt_fm1), 1.0)
        u_sh_f = (dt_fm1 * B_fm1)[:, None] * x_m1
        ac_fw, sl_fw = tl.associative_scan(
            (tl.broadcast_to(a_sh_f[:, None], (CHUNK, BLOCK_P)), u_sh_f),
            axis=0,
            combine_fn=_affine_combine,
        )
        s_prev_fw = ac_fw * init_fw[None, :] + sl_fw
        y_acc += C_prev[:, None] * s_prev_fw

        # Backward shifted output y_bw[t] = C_bw[t+1] * s_bw[t+1]
        init_bw = tl.load(init_bw_ptr + cs_off, mask=p_mask, other=0.0)
        tp1_valid = t_p1 < L
        sh_b_mask = (offs_k < CHUNK - 1) & tp1_valid
        C_next = tl.load(bc_base + t_p1 * s_bcl + 3, mask=tp1_valid, other=0.0).to(
            tl.float32
        )
        dt_bp1 = tl.load(dt_base + t_p1 * s_dtl + H, mask=sh_b_mask, other=0.0).to(
            tl.float32
        )
        B_bp1 = tl.load(bc_base + t_p1 * s_bcl + 2, mask=sh_b_mask, other=0.0).to(
            tl.float32
        )
        x_p1 = tl.load(
            x_base + t_p1[:, None] * s_xl + offs_p[None, :],
            mask=sh_b_mask[:, None] & p_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        a_sh_b = tl.where(sh_b_mask, tl.exp(A_h * dt_bp1), 1.0)
        u_sh_b = (dt_bp1 * B_bp1)[:, None] * x_p1
        ac_bw, sl_bw = tl.associative_scan(
            (tl.broadcast_to(a_sh_b[:, None], (CHUNK, BLOCK_P)), u_sh_b),
            axis=0,
            combine_fn=_affine_combine,
            reverse=True,
        )
        s_next_bw = ac_bw * init_bw[None, :] + sl_bw
        y_acc += C_next[:, None] * s_next_bw

        tl.store(y_base + t[:, None] * s_yl + offs_p[None, :], y_acc, mask=tp_mask)

    @triton.jit
    def _bi_ema_bwd_stage1_kernel(
        dy_ptr,
        dt_ptr,
        A_ptr,
        BC_ptr,
        dca_fw_ptr,
        dcs_fw_ptr,
        dca_bw_ptr,
        dcs_bw_ptr,
        L: tl.constexpr,
        H: tl.constexpr,
        P: tl.constexpr,
        nchunks: tl.constexpr,
        n_p_tiles: tl.constexpr,
        s_dyb,
        s_dyl,
        s_dyh,
        s_dtb,
        s_dtl,
        s_bcb,
        s_bcl,
        CHUNK: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid_bhp = tl.program_id(0)
        c = tl.program_id(1)
        p_tile = pid_bhp % n_p_tiles
        bh = pid_bhp // n_p_tiles
        h = bh % H
        b = bh // H

        offs_k = tl.arange(0, CHUNK)
        offs_p = p_tile * BLOCK_P + tl.arange(0, BLOCK_P)
        t = c * CHUNK + offs_k
        t_m1 = t - 1
        t_p1 = t + 1
        t_mask = t < L
        tp1_mask = t_p1 < L
        tm1_mask = (t > 0) & t_mask
        p_mask = offs_p < P
        A_h = tl.load(A_ptr + h).to(tl.float32)

        dy_base = dy_ptr + b * s_dyb + h * s_dyh
        dt_base = dt_ptr + b * s_dtb + h
        bc_base = BC_ptr + b * s_bcb

        # Adjoint for forward direction: ds_fw[t] = alpha_fw[t+1] * ds_fw[t+1] + C_fw[t] * dy[t+1]
        dt_fp1 = tl.load(dt_base + t_p1 * s_dtl, mask=tp1_mask, other=0.0).to(
            tl.float32
        )
        C_ft = tl.load(bc_base + t * s_bcl + 1, mask=tp1_mask, other=0.0).to(
            tl.float32
        )
        dy_p1 = tl.load(
            dy_base + t_p1[:, None] * s_dyl + offs_p[None, :],
            mask=tp1_mask[:, None] & p_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        adt_fw = tl.where(tp1_mask, A_h * dt_fp1, 0.0)
        a_adj_f = tl.where(tp1_mask, tl.exp(adt_fw), 1.0)
        g_adj_f = C_ft[:, None] * dy_p1
        _, dsf_loc = tl.associative_scan(
            (tl.broadcast_to(a_adj_f[:, None], (CHUNK, BLOCK_P)), g_adj_f),
            axis=0,
            combine_fn=_affine_combine,
            reverse=True,
        )
        ds_fw_end = tl.sum(tl.where((offs_k == 0)[:, None], dsf_loc, 0.0), axis=0)

        # Adjoint for backward direction: ds_bw[t] = alpha_bw[t-1] * ds_bw[t-1] + C_bw[t] * dy[t-1]
        dt_bm1 = tl.load(dt_base + t_m1 * s_dtl + H, mask=tm1_mask, other=0.0).to(
            tl.float32
        )
        C_bt = tl.load(bc_base + t * s_bcl + 3, mask=tm1_mask, other=0.0).to(
            tl.float32
        )
        dy_m1 = tl.load(
            dy_base + t_m1[:, None] * s_dyl + offs_p[None, :],
            mask=tm1_mask[:, None] & p_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        adt_bw = tl.where(tm1_mask, A_h * dt_bm1, 0.0)
        a_adj_b = tl.where(tm1_mask, tl.exp(adt_bw), 1.0)
        g_adj_b = C_bt[:, None] * dy_m1
        _, dsb_loc = tl.associative_scan(
            (tl.broadcast_to(a_adj_b[:, None], (CHUNK, BLOCK_P)), g_adj_b),
            axis=0,
            combine_fn=_affine_combine,
        )
        ds_bw_end = tl.sum(
            tl.where((offs_k == CHUNK - 1)[:, None], dsb_loc, 0.0), axis=0
        )

        cs_off = ((b * nchunks + c) * H + h) * P + offs_p
        tl.store(dcs_fw_ptr + cs_off, ds_fw_end, mask=p_mask)
        tl.store(dcs_bw_ptr + cs_off, ds_bw_end, mask=p_mask)
        if p_tile == 0:
            ca_off = (b * nchunks + c) * H + h
            tl.store(dca_fw_ptr + ca_off, tl.exp(tl.sum(adt_fw, axis=0)))
            tl.store(dca_bw_ptr + ca_off, tl.exp(tl.sum(adt_bw, axis=0)))

    @triton.jit
    def _bi_ema_bwd_stage3_kernel(
        x_ptr,
        dy_ptr,
        dt_ptr,
        A_ptr,
        BC_ptr,
        d_ptr,
        init_fw_ptr,
        init_bw_ptr,
        dinit_fw_ptr,
        dinit_bw_ptr,
        dx_ptr,
        dd_part_ptr,
        ddt_part_ptr,
        dBC_part_ptr,
        dA_part_ptr,
        B_dim: tl.constexpr,
        L: tl.constexpr,
        H: tl.constexpr,
        P: tl.constexpr,
        nchunks: tl.constexpr,
        n_p_tiles: tl.constexpr,
        s_xb,
        s_xl,
        s_xh,
        s_dyb,
        s_dyl,
        s_dyh,
        s_dtb,
        s_dtl,
        s_bcb,
        s_bcl,
        s_db,
        s_dl,
        s_dxb,
        s_dxl,
        s_dxh,
        CHUNK: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        pid_bhp = tl.program_id(0)
        c = tl.program_id(1)
        p_tile = pid_bhp % n_p_tiles
        bh = pid_bhp // n_p_tiles
        h = bh % H
        b = bh // H

        offs_k = tl.arange(0, CHUNK)
        offs_p = p_tile * BLOCK_P + tl.arange(0, BLOCK_P)
        t = c * CHUNK + offs_k
        t_m1 = t - 1
        t_p1 = t + 1
        t_mask = t < L
        tp1_mask = t_p1 < L
        tm1_mask = (t > 0) & t_mask
        p_mask = offs_p < P
        tp_mask = t_mask[:, None] & p_mask[None, :]

        A_h = tl.load(A_ptr + h).to(tl.float32)

        x_base = x_ptr + b * s_xb + h * s_xh
        dy_base = dy_ptr + b * s_dyb + h * s_dyh
        dt_base = dt_ptr + b * s_dtb + h
        bc_base = BC_ptr + b * s_bcb
        d_base = d_ptr + b * s_db + h

        x_tile = tl.load(
            x_base + t[:, None] * s_xl + offs_p[None, :], mask=tp_mask, other=0.0
        ).to(tl.float32)
        dy_tile = tl.load(
            dy_base + t[:, None] * s_dyl + offs_p[None, :], mask=tp_mask, other=0.0
        ).to(tl.float32)
        d_tile = tl.load(d_base + t * s_dl, mask=t_mask, other=0.0).to(tl.float32)
        dx_acc = d_tile[:, None] * dy_tile
        dd_acc = tl.sum(dy_tile * x_tile, axis=1)

        cs_off = ((b * nchunks + c) * H + h) * P + offs_p

        # ---- Forward direction ----
        init_fw = tl.load(init_fw_ptr + cs_off, mask=p_mask, other=0.0)
        dinit_fw = tl.load(dinit_fw_ptr + cs_off, mask=p_mask, other=0.0)

        dt_f = tl.load(dt_base + t * s_dtl, mask=t_mask, other=0.0).to(tl.float32)
        B_f = tl.load(bc_base + t * s_bcl + 0, mask=t_mask, other=0.0).to(tl.float32)
        C_f = tl.load(bc_base + t * s_bcl + 1, mask=t_mask, other=0.0).to(tl.float32)
        alpha_f = tl.where(t_mask, tl.exp(A_h * dt_f), 1.0)
        u_f = (dt_f * B_f)[:, None] * x_tile

        sh_f_mask = (offs_k > 0) & (t_m1 < L)
        dt_fm1 = tl.load(dt_base + t_m1 * s_dtl, mask=sh_f_mask, other=0.0).to(
            tl.float32
        )
        B_fm1 = tl.load(bc_base + t_m1 * s_bcl + 0, mask=sh_f_mask, other=0.0).to(
            tl.float32
        )
        x_m1 = tl.load(
            x_base + t_m1[:, None] * s_xl + offs_p[None, :],
            mask=sh_f_mask[:, None] & p_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        a_sh_f = tl.where(sh_f_mask, tl.exp(A_h * dt_fm1), 1.0)
        u_sh_f = (dt_fm1 * B_fm1)[:, None] * x_m1
        ac_prev, sl_prev = tl.associative_scan(
            (tl.broadcast_to(a_sh_f[:, None], (CHUNK, BLOCK_P)), u_sh_f),
            axis=0,
            combine_fn=_affine_combine,
        )
        s_prev_fw = ac_prev * init_fw[None, :] + sl_prev
        s_cur_fw = alpha_f[:, None] * s_prev_fw + u_f

        dy_p1 = tl.load(
            dy_base + t_p1[:, None] * s_dyl + offs_p[None, :],
            mask=tp1_mask[:, None] & p_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        dt_fp1 = tl.load(dt_base + t_p1 * s_dtl, mask=tp1_mask, other=0.0).to(
            tl.float32
        )
        a_adj_f = tl.where(tp1_mask, tl.exp(A_h * dt_fp1), 1.0)
        g_adj_f = tl.where(tp1_mask[:, None], C_f[:, None] * dy_p1, 0.0)
        ac_adj_f, dsl_f = tl.associative_scan(
            (tl.broadcast_to(a_adj_f[:, None], (CHUNK, BLOCK_P)), g_adj_f),
            axis=0,
            combine_fn=_affine_combine,
            reverse=True,
        )
        ds_fw = ac_adj_f * dinit_fw[None, :] + dsl_f

        dx_acc += (dt_f * B_f)[:, None] * ds_fw
        dC_fw = tl.sum(tl.where(tp1_mask[:, None], dy_p1 * s_cur_fw, 0.0), axis=1)
        x_ds_fw = tl.sum(x_tile * ds_fw, axis=1)
        dB_fw = dt_f * x_ds_fw
        da_alpha_fw = alpha_f * tl.sum(ds_fw * s_prev_fw, axis=1)
        ddt_fw = A_h * da_alpha_fw + B_f * x_ds_fw
        dA_acc = tl.sum(tl.where(t_mask, dt_f * da_alpha_fw, 0.0))

        # ---- Backward direction ----
        init_bw = tl.load(init_bw_ptr + cs_off, mask=p_mask, other=0.0)
        dinit_bw = tl.load(dinit_bw_ptr + cs_off, mask=p_mask, other=0.0)

        dt_b = tl.load(dt_base + t * s_dtl + H, mask=t_mask, other=0.0).to(tl.float32)
        B_b = tl.load(bc_base + t * s_bcl + 2, mask=t_mask, other=0.0).to(tl.float32)
        C_b = tl.load(bc_base + t * s_bcl + 3, mask=t_mask, other=0.0).to(tl.float32)
        alpha_b = tl.where(t_mask, tl.exp(A_h * dt_b), 1.0)
        u_b = (dt_b * B_b)[:, None] * x_tile

        sh_b_mask = (offs_k < CHUNK - 1) & tp1_mask
        dt_bp1 = tl.load(dt_base + t_p1 * s_dtl + H, mask=sh_b_mask, other=0.0).to(
            tl.float32
        )
        B_bp1 = tl.load(bc_base + t_p1 * s_bcl + 2, mask=sh_b_mask, other=0.0).to(
            tl.float32
        )
        x_p1 = tl.load(
            x_base + t_p1[:, None] * s_xl + offs_p[None, :],
            mask=sh_b_mask[:, None] & p_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        a_sh_b = tl.where(sh_b_mask, tl.exp(A_h * dt_bp1), 1.0)
        u_sh_b = (dt_bp1 * B_bp1)[:, None] * x_p1
        ac_next, sl_next = tl.associative_scan(
            (tl.broadcast_to(a_sh_b[:, None], (CHUNK, BLOCK_P)), u_sh_b),
            axis=0,
            combine_fn=_affine_combine,
            reverse=True,
        )
        s_next_bw = ac_next * init_bw[None, :] + sl_next
        s_cur_bw = alpha_b[:, None] * s_next_bw + u_b

        dy_m1 = tl.load(
            dy_base + t_m1[:, None] * s_dyl + offs_p[None, :],
            mask=tm1_mask[:, None] & p_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        dt_bm1 = tl.load(dt_base + t_m1 * s_dtl + H, mask=tm1_mask, other=0.0).to(
            tl.float32
        )
        a_adj_b = tl.where(tm1_mask, tl.exp(A_h * dt_bm1), 1.0)
        g_adj_b = tl.where(tm1_mask[:, None], C_b[:, None] * dy_m1, 0.0)
        ac_adj_b, dsl_b = tl.associative_scan(
            (tl.broadcast_to(a_adj_b[:, None], (CHUNK, BLOCK_P)), g_adj_b),
            axis=0,
            combine_fn=_affine_combine,
        )
        ds_bw = ac_adj_b * dinit_bw[None, :] + dsl_b

        dx_acc += (dt_b * B_b)[:, None] * ds_bw
        dC_bw = tl.sum(tl.where(tm1_mask[:, None], dy_m1 * s_cur_bw, 0.0), axis=1)
        x_ds_bw = tl.sum(x_tile * ds_bw, axis=1)
        dB_bw = dt_b * x_ds_bw
        da_alpha_bw = alpha_b * tl.sum(ds_bw * s_next_bw, axis=1)
        ddt_bw = A_h * da_alpha_bw + B_b * x_ds_bw
        dA_acc += tl.sum(tl.where(t_mask, dt_b * da_alpha_bw, 0.0))

        dx_base = dx_ptr + b * s_dxb + h * s_dxh
        tl.store(
            dx_base + t[:, None] * s_dxl + offs_p[None, :], dx_acc, mask=tp_mask
        )

        # Deterministic outputs; when n_p_tiles == 1 (headdim <= 128) dd/ddt write directly!
        pt_b_l_h = ((p_tile * B_dim + b) * L + t) * H + h
        tl.store(dd_part_ptr + pt_b_l_h, dd_acc, mask=t_mask)

        pt_b_l_2h = ((p_tile * B_dim + b) * L + t) * (2 * H) + h
        tl.store(ddt_part_ptr + pt_b_l_2h, ddt_fw, mask=t_mask)
        tl.store(ddt_part_ptr + pt_b_l_2h + H, ddt_bw, mask=t_mask)

        hp_b_l_4 = ((((h * n_p_tiles + p_tile) * B_dim + b) * L + t)) * 4
        tl.store(dBC_part_ptr + hp_b_l_4 + 0, dB_fw, mask=t_mask)
        tl.store(dBC_part_ptr + hp_b_l_4 + 1, dC_fw, mask=t_mask)
        tl.store(dBC_part_ptr + hp_b_l_4 + 2, dB_bw, mask=t_mask)
        tl.store(dBC_part_ptr + hp_b_l_4 + 3, dC_bw, mask=t_mask)

        da_off = ((b * n_p_tiles + p_tile) * nchunks + c) * H + h
        tl.store(dA_part_ptr + da_off, dA_acc)


def _num_warps(block_p: int) -> int:
    if block_p >= 128:
        return 8
    if block_p >= 64:
        return 4
    return 2


def _fwd_triton(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    BC: torch.Tensor,
    d_term: torch.Tensor,
):
    bsz, seqlen, nheads, headdim = x.shape
    nchunks = math.ceil(seqlen / CHUNK_L)
    block_p = min(128, triton.next_power_of_2(headdim))
    n_p_tiles = math.ceil(headdim / block_p)
    nw = _num_warps(block_p)

    ca_fw = torch.empty((bsz, nchunks, nheads), device=x.device, dtype=torch.float32)
    cs_fw = torch.empty(
        (bsz, nchunks, nheads, headdim), device=x.device, dtype=torch.float32
    )
    ca_bw = torch.empty_like(ca_fw)
    cs_bw = torch.empty_like(cs_fw)
    init_fw = torch.empty_like(cs_fw)
    init_bw = torch.empty_like(cs_bw)
    y = torch.empty_like(x)

    _bi_ema_fwd_stage1_kernel[(bsz * nheads * n_p_tiles, nchunks)](
        x,
        dt,
        A,
        BC,
        ca_fw,
        cs_fw,
        ca_bw,
        cs_bw,
        L=seqlen,
        H=nheads,
        P=headdim,
        nchunks=nchunks,
        n_p_tiles=n_p_tiles,
        s_xb=x.stride(0),
        s_xl=x.stride(1),
        s_xh=x.stride(2),
        s_dtb=dt.stride(0),
        s_dtl=dt.stride(1),
        s_bcb=BC.stride(0),
        s_bcl=BC.stride(1),
        CHUNK=CHUNK_L,
        BLOCK_P=block_p,
        num_warps=nw,
    )
    _bi_ema_stage2_kernel[(bsz * nheads * n_p_tiles,)](
        ca_fw,
        cs_fw,
        init_fw,
        ca_bw,
        cs_bw,
        init_bw,
        H=nheads,
        P=headdim,
        nchunks=nchunks,
        n_p_tiles=n_p_tiles,
        BLOCK_P=block_p,
        num_warps=nw,
    )
    _bi_ema_fwd_stage3_kernel[(bsz * nheads * n_p_tiles, nchunks)](
        x,
        dt,
        A,
        BC,
        d_term,
        init_fw,
        init_bw,
        y,
        L=seqlen,
        H=nheads,
        P=headdim,
        nchunks=nchunks,
        n_p_tiles=n_p_tiles,
        s_xb=x.stride(0),
        s_xl=x.stride(1),
        s_xh=x.stride(2),
        s_dtb=dt.stride(0),
        s_dtl=dt.stride(1),
        s_bcb=BC.stride(0),
        s_bcl=BC.stride(1),
        s_db=d_term.stride(0),
        s_dl=d_term.stride(1),
        s_yb=y.stride(0),
        s_yl=y.stride(1),
        s_yh=y.stride(2),
        CHUNK=CHUNK_L,
        BLOCK_P=block_p,
        num_warps=nw,
    )
    return y, init_fw, init_bw


def _bwd_triton(
    dy: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    BC: torch.Tensor,
    d_term: torch.Tensor,
    init_fw: torch.Tensor,
    init_bw: torch.Tensor,
):
    bsz, seqlen, nheads, headdim = x.shape
    nchunks = math.ceil(seqlen / CHUNK_L)
    block_p = min(128, triton.next_power_of_2(headdim))
    n_p_tiles = math.ceil(headdim / block_p)
    nw = _num_warps(block_p)

    dca_fw = torch.empty((bsz, nchunks, nheads), device=x.device, dtype=torch.float32)
    dcs_fw = torch.empty(
        (bsz, nchunks, nheads, headdim), device=x.device, dtype=torch.float32
    )
    dca_bw = torch.empty_like(dca_fw)
    dcs_bw = torch.empty_like(dcs_fw)
    dinit_fw = torch.empty_like(dcs_fw)
    dinit_bw = torch.empty_like(dcs_bw)

    _bi_ema_bwd_stage1_kernel[(bsz * nheads * n_p_tiles, nchunks)](
        dy,
        dt,
        A,
        BC,
        dca_fw,
        dcs_fw,
        dca_bw,
        dcs_bw,
        L=seqlen,
        H=nheads,
        P=headdim,
        nchunks=nchunks,
        n_p_tiles=n_p_tiles,
        s_dyb=dy.stride(0),
        s_dyl=dy.stride(1),
        s_dyh=dy.stride(2),
        s_dtb=dt.stride(0),
        s_dtl=dt.stride(1),
        s_bcb=BC.stride(0),
        s_bcl=BC.stride(1),
        CHUNK=CHUNK_L,
        BLOCK_P=block_p,
        num_warps=nw,
    )
    _bi_ema_stage2_kernel[(bsz * nheads * n_p_tiles,)](
        dca_bw,
        dcs_bw,
        dinit_bw,
        dca_fw,
        dcs_fw,
        dinit_fw,
        H=nheads,
        P=headdim,
        nchunks=nchunks,
        n_p_tiles=n_p_tiles,
        BLOCK_P=block_p,
        num_warps=nw,
    )

    dx = torch.empty_like(x)
    dd_part = (
        torch.empty((bsz, seqlen, nheads), device=x.device, dtype=d_term.dtype)
        if n_p_tiles == 1
        else torch.empty(
            (n_p_tiles, bsz, seqlen, nheads), device=x.device, dtype=torch.float32
        )
    )
    ddt_part = (
        torch.empty((bsz, seqlen, 2 * nheads), device=x.device, dtype=dt.dtype)
        if n_p_tiles == 1
        else torch.empty(
            (n_p_tiles, bsz, seqlen, 2 * nheads), device=x.device, dtype=torch.float32
        )
    )
    dBC_part = torch.empty(
        (nheads * n_p_tiles, bsz, seqlen, 4), device=x.device, dtype=torch.float32
    )
    dA_part = torch.empty(
        (bsz * n_p_tiles * nchunks, nheads), device=x.device, dtype=torch.float32
    )

    _bi_ema_bwd_stage3_kernel[(bsz * nheads * n_p_tiles, nchunks)](
        x,
        dy,
        dt,
        A,
        BC,
        d_term,
        init_fw,
        init_bw,
        dinit_fw,
        dinit_bw,
        dx,
        dd_part,
        ddt_part,
        dBC_part,
        dA_part,
        B_dim=bsz,
        L=seqlen,
        H=nheads,
        P=headdim,
        nchunks=nchunks,
        n_p_tiles=n_p_tiles,
        s_xb=x.stride(0),
        s_xl=x.stride(1),
        s_xh=x.stride(2),
        s_dyb=dy.stride(0),
        s_dyl=dy.stride(1),
        s_dyh=dy.stride(2),
        s_dtb=dt.stride(0),
        s_dtl=dt.stride(1),
        s_bcb=BC.stride(0),
        s_bcl=BC.stride(1),
        s_db=d_term.stride(0),
        s_dl=d_term.stride(1),
        s_dxb=dx.stride(0),
        s_dxl=dx.stride(1),
        s_dxh=dx.stride(2),
        CHUNK=CHUNK_L,
        BLOCK_P=block_p,
        num_warps=nw,
    )
    dd = dd_part if n_p_tiles == 1 else dd_part.sum(dim=0).to(d_term.dtype)
    ddt = ddt_part if n_p_tiles == 1 else ddt_part.sum(dim=0).to(dt.dtype)
    dBC = dBC_part.sum(dim=0).to(BC.dtype)
    dA = dA_part.sum(dim=0).to(A.dtype)
    return dx, ddt, dA, dBC, dd


@torch.library.custom_op("baskerville::bi_ema_scan_fwd", mutates_args=())
def _bi_ema_scan_fwd_op(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    BC: torch.Tensor,
    d_term: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not HAS_TRITON or not x.is_cuda:
        y = bi_ema_scan_ref(x, dt, A, BC, d_term)
        return (
            y,
            x.new_empty((0,), dtype=torch.float32),
            x.new_empty((0,), dtype=torch.float32),
        )
    return _fwd_triton(x, dt, A, BC, d_term)


@_bi_ema_scan_fwd_op.register_fake
def _bi_ema_scan_fwd_fake(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    BC: torch.Tensor,
    d_term: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, seqlen, nheads, headdim = x.shape
    nchunks = math.ceil(seqlen / CHUNK_L)
    if not HAS_TRITON or not x.is_cuda:
        return (
            torch.empty_like(x),
            x.new_empty((0,), dtype=torch.float32),
            x.new_empty((0,), dtype=torch.float32),
        )
    init_fw = x.new_empty((bsz, nchunks, nheads, headdim), dtype=torch.float32)
    init_bw = x.new_empty((bsz, nchunks, nheads, headdim), dtype=torch.float32)
    return torch.empty_like(x), init_fw, init_bw


@torch.library.custom_op("baskerville::bi_ema_scan_bwd", mutates_args=())
def _bi_ema_scan_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    BC: torch.Tensor,
    d_term: torch.Tensor,
    init_fw: torch.Tensor,
    init_bw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dy = dy.contiguous()
    if not HAS_TRITON or not x.is_cuda:
        with torch.inference_mode(False), torch.enable_grad():
            x_ = x.detach().clone().requires_grad_(True)
            dt_ = dt.detach().clone().requires_grad_(True)
            A_ = A.detach().clone().requires_grad_(True)
            BC_ = BC.detach().clone().requires_grad_(True)
            d_ = d_term.detach().clone().requires_grad_(True)
            y_ = bi_ema_scan_ref(x_, dt_, A_, BC_, d_)
            return torch.autograd.grad(y_, (x_, dt_, A_, BC_, d_), dy.detach().clone())
    return _bwd_triton(dy, x, dt, A, BC, d_term, init_fw, init_bw)


@_bi_ema_scan_bwd_op.register_fake
def _bi_ema_scan_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    BC: torch.Tensor,
    d_term: torch.Tensor,
    init_fw: torch.Tensor,
    init_bw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty_like(x),
        torch.empty_like(dt),
        torch.empty_like(A),
        torch.empty_like(BC),
        torch.empty_like(d_term),
    )


def _bi_ema_setup_context(ctx, inputs, output):
    x, dt, A, BC, d_term = inputs
    _, init_fw, init_bw = output
    ctx.save_for_backward(x, dt, A, BC, d_term, init_fw, init_bw)


def _bi_ema_backward(ctx, dy, _dinit_fw, _dinit_bw):
    x, dt, A, BC, d_term, init_fw, init_bw = ctx.saved_tensors
    return _bi_ema_scan_bwd_op(dy, x, dt, A, BC, d_term, init_fw, init_bw)


_bi_ema_scan_fwd_op.register_autograd(
    _bi_ema_backward, setup_context=_bi_ema_setup_context
)


def bi_ema_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    BC: torch.Tensor,
    d_term: torch.Tensor,
) -> torch.Tensor:
    """Bidirectional rank-1 (d_state=1, ngroups=1) EMA scan with skip term."""
    if x.stride(-1) != 1:
        x = x.contiguous()
    if dt.stride(-1) != 1:
        dt = dt.contiguous()
    if BC.stride(-1) != 1:
        BC = BC.contiguous()
    if d_term.stride(-1) != 1:
        d_term = d_term.contiguous()
    return _bi_ema_scan_fwd_op(x, dt, A, BC, d_term)[0]
