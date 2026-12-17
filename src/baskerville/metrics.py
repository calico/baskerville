import copy
import itertools
import math
import operator

import numpy as np
import torch
import torch.nn as nn
from torch.nn.modules.loss import _Loss

from baskerville import dataset


class Loss:
    """Basic mean metric."""

    def __init__(self):
        self._sum = 0
        self._count = 0

    def update(self, loss, n):
        """Update metric state for a batch."""
        self._sum += loss
        self._count += n

    def compute(self):
        """Compute Loss result from state."""
        return self._sum / self._count

    def reset(self):
        """Reset metric state."""
        self._sum = 0
        self._count = 0


def _accumulation_device(device):
    # MPS has no float64 storage or arithmetic.
    device = torch.device(device)
    return torch.device("cpu") if device.type == "mps" else device


class TrackMetrics:
    """Streaming per-track Pearson R and R² of (batch, tracks, positions) preds and targets.

    update() takes an optional (batch, positions) mask of the positions to score (genes).
    Each batch is reduced in float32 on its device to per-track means, centered sums of
    squares and products, and squared error; these merge into a float64 running state
    (Chan et al.). compute() returns per-track (r, r2) as float32 CPU tensors: NaN with
    fewer than two pairs, and r NaN without variance. For constant targets R² is 1
    for an exact fit and 0 otherwise. Nonfinite squared error gives NaN.
    """

    _chunk_pairs = 1 << 24  # 64 MiB per float32 temporary, or one track if larger

    def __init__(self, num_outputs: int):
        self.num_outputs = num_outputs
        self.reset()

    def reset(self):
        self.moments = None  # (6, T): mean p, mean y, Spp, Syy, Spy, SSE
        self.count = None

    @torch.no_grad()
    def update(self, preds, target, mask=None):
        b, t, length = preds.shape
        if target.shape != preds.shape or t != self.num_outputs:
            raise ValueError(
                f"preds and target must have the same (batch, {self.num_outputs}, "
                f"positions) shape; got {tuple(preds.shape)}, {tuple(target.shape)}"
            )
        if mask is not None and mask.shape != (b, length):
            raise ValueError(f"mask must have shape (batch, positions) = {(b, length)}")
        if b * length == 0:
            return
        m = None if mask is None else mask.bool()[:, None, :]
        if m is None:
            n = torch.tensor(b * length, device=preds.device)
            first_b, first_pos = 0, 0
        else:
            n = m.sum()
            has_pairs = n > 0
            first = m.reshape(-1).int().argmax().view(1)
            first_b, first_pos = first // length, first % length
        divisor = n.clamp(min=1)

        def total(x):
            if m is not None:
                x = torch.where(m, x, 0)
            return x.sum(dim=(0, 2))

        def mean(x):
            # Center on an observed value so a constant track has exactly zero variance.
            origin = x[first_b, :, first_pos].reshape(-1)
            result = origin + total(x - origin[:, None]) / divisor
            return result if m is None else torch.where(has_pairs, result, 0)

        chunk = max(1, self._chunk_pairs // (b * length))
        sums = torch.empty(8, t, device=preds.device, dtype=torch.float32)
        for start in range(0, t, chunk):
            sl = slice(start, start + chunk)
            p, y = preds[:, sl].float(), target[:, sl].float()
            mp, my = mean(p), mean(y)
            dp, dy = p - mp[:, None], y - my[:, None]
            sums[:, sl] = torch.stack(
                (
                    mp,
                    my,
                    total(dp),
                    total(dy),
                    total(dp * dp),
                    total(dy * dy),
                    total(dp * dy),
                    total((y - p).square_()),
                )
            )
        # Correct the float32 means and centered sums, then merge in float64.
        device = _accumulation_device(preds.device)
        mp, my, sp, sy, spp, syy, spy, sse = sums.to(device).double()
        n = n.to(device).double()
        divisor = n.clamp(min=1)
        ep, ey = sp / divisor, sy / divisor
        batch = torch.stack(
            (mp + ep, my + ey, spp - sp * ep, syy - sy * ey, spy - sp * ey, sse)
        )

        if self.moments is None:
            self.moments, self.count = torch.zeros_like(batch), torch.zeros_like(n)
        count = self.count + n
        weight = n / count.clamp(min=1)
        dmp, dmy = batch[:2] - self.moments[:2]
        self.moments[0] += dmp * weight
        self.moments[1] += dmy * weight
        between = torch.stack((dmp * dmp, dmy * dmy, dmp * dmy)) * (self.count * weight)
        self.moments[2:5] += batch[2:5] + between
        self.moments[5] += batch[5]
        self.count = count

    def compute(self):
        nan = torch.full((self.num_outputs,), torch.nan)
        if self.moments is None or self.count.item() < 2:
            return nan, nan.clone()
        spp, syy, spy, sse = self.moments[2:].cpu()
        r = torch.where((spp > 0) & (syy > 0), spy / (spp * syy).sqrt(), torch.nan)
        r2 = torch.where(syy == 0, (sse == 0).double(), 1 - sse / syy)
        r2.masked_fill_(~sse.isfinite(), torch.nan)
        return r.float(), r2.float()


def qmap_tables(hists):
    """Quantile-normalization lookup tables from per-track value histograms.

    Exactly qnorm's map for the histogrammed data: the group reference is the
    average of the tracks' sorted columns, and a value occupying ranks [s, e)
    in its track maps to the mean reference over [s, e) (ties averaged). Values
    absent from a track interpolate between its present values and clamp
    outside them, so any fp16 prediction has an entry.

    Args:
        hists: (T, dataset.NUM_HIST_BINS) counts per fp16 bit pattern, with
            equal totals.

    Returns:
        np.ndarray (T, NUM_HIST_BINS) float32 tables, indexed by bit pattern.
    """
    hists = np.asarray(hists, dtype=np.int64)
    totals = hists.sum(axis=1)
    if totals.min() == 0 or totals.min() != totals.max():
        raise ValueError("target histograms must have equal nonzero totals")
    values = np.arange(dataset.NUM_HIST_BINS, dtype=np.uint16).view(np.float16)
    values = values.astype(np.float64)

    # per track: present values and the rank bounds of their tie blocks
    knots = []
    for h in hists:
        nz = np.flatnonzero(h)
        knots.append((nz, np.concatenate([[0], np.cumsum(h[nz])])))

    # the reference (mean sorted column) is a step function of rank: it starts
    # at the mean minimum and steps by (value change) / T at every track's
    # block bound; sweep all bounds in order for its running sum
    num_tracks, num_ranks = len(hists), totals[0]
    pos = np.concatenate([b[1:-1] for _, b in knots])
    step = np.concatenate([np.diff(values[nz]) for nz, _ in knots])
    order = np.argsort(pos, kind="stable")
    ref_pos = np.concatenate([[0], pos[order], [num_ranks]])
    ref_level = sum(values[nz[0]] for nz, _ in knots)
    ref_level = (
        ref_level + np.concatenate([[0.0], np.cumsum(step[order])])
    ) / num_tracks
    ref_sum = np.concatenate([[0.0], np.cumsum(ref_level * np.diff(ref_pos))])

    tables = np.empty(hists.shape, dtype=np.float32)
    for t, (nz, bounds) in enumerate(knots):
        block_sum = np.diff(np.interp(bounds, ref_pos, ref_sum))
        tables[t] = np.interp(values, values[nz], block_sum / np.diff(bounds))
    return tables


def qmap_knots(hists, num_knots: int = 256, tables=None):
    """Piecewise-linear knots approximating each track's qmap_tables map.

    x knots are present values at quantile levels 1 − 10^(−s), s evenly spaced
    over [0, 8], plus the last present value: dense in the upper tail, where
    evenly spaced quantiles would leave a track's peaks a few segments. q knots
    are the table values there, unaltered, so flat
    stretches of the reference stay flat. A constant track gets two knots with
    equal q. Tracks with fewer knots are padded past the last one with q held.

    Args:
        tables: qmap_tables(hists), if already computed.

    Returns:
        (xk, qk) np.ndarray (T, num_knots) float64.
    """
    hists = np.asarray(hists)
    tables = qmap_tables(hists) if tables is None else tables
    values = np.arange(dataset.NUM_HIST_BINS, dtype=np.uint16).view(np.float16)
    values = values.astype(np.float64)
    levels = np.append(1 - 10 ** -np.linspace(0, 8, num_knots - 1), 1)
    xk, qk = np.empty((len(hists), num_knots)), np.empty((len(hists), num_knots))
    for t, h in enumerate(hists):
        nz = np.flatnonzero(h)
        cdf = np.cumsum(h[nz]) / h[nz].sum()
        idx = np.searchsorted(cdf, levels)
        idx = nz[np.unique(np.minimum(idx, len(nz) - 1))]
        x, q = values[idx], tables[t, idx].astype(np.float64)
        if len(x) == 1:
            x, q = np.array([x[0], x[0] + 1]), np.array([q[0], q[0]])
        pad = np.arange(1, num_knots - len(x) + 1)
        xk[t] = np.concatenate([x, x[-1] + pad])
        qk[t] = np.concatenate([q, np.full(len(pad), q[-1])])
    return xk, qk


def qmap_apply(x, xk, qk, clamp=True):
    """Map x (T, N) through per-track knots (T, K); clamped outside the knots,
    else extended along the end segments."""
    x = torch.clamp(x, xk[:, :1], xk[:, -1:]) if clamp else x
    x = x.contiguous()
    i1 = torch.searchsorted(xk, x).clamp(1, xk.shape[1] - 1)
    i0 = i1 - 1
    x0, x1 = xk.gather(1, i0), xk.gather(1, i1)
    q0, q1 = qk.gather(1, i0), qk.gather(1, i1)
    return q0 + (q1 - q0) / (x1 - x0) * (x - x0)


def isotonic(y, w):
    """Weighted nondecreasing least-squares fit of each row of y (T, K), w > 0.

    Exact, by the max-min formula: f_k = max_{i<=k} min_{j>=k} mean(y[i..j]).
    """
    W = nn.functional.pad(w.cumsum(1), (1, 0))
    S = nn.functional.pad((w * y).cumsum(1), (1, 0))
    mean = (S[:, None, 1:] - S[:, :-1, None]) / (W[:, None, 1:] - W[:, :-1, None])
    tail_min = mean.flip(2).cummin(2).values.flip(2)  # [i, k]: min over j >= k
    k = torch.arange(y.shape[1], device=y.device)
    return tail_min.masked_fill(k[:, None] > k[None, :], -torch.inf).amax(1)


def iso_bins(hists, tables, num_bins):
    """(num_bins + 1,) bin edges for a group mean of mapped tracks.

    The lowest mapped value, then log-spaced from it plus the smallest step one
    track can move the group mean, up to the highest mapped value.
    """
    q = [t[np.flatnonzero(h)] for h, t in zip(hists, tables)]
    lo, hi = min(v[0] for v in q), max(v[-1] for v in q)
    delta = min((v[1] - v[0] for v in q if len(v) > 1), default=1.0) / len(q)
    span = np.geomspace(delta, max(hi - lo, 2 * delta), num_bins)
    return lo + np.concatenate([[0], span])


class QmapCrossTrackLoss(nn.Module):
    """Cross-track specificity loss in differentiable quantile-mapped space.

    For each group of SpecPearsonCorrCoef (strand sums, >= group_min tracks),
    map preds and targets through qmap_knots. With a, b the group-centered
    mapped pred and target (the group mean at each position subtracted), the
    per-track loss over the batch's positions (position-weighted) is, by form:

    - mse: mean of (a - b)^2.
    - dot: mean of (a - b)^2 - a^2, i.e. mse without the penalty on a's own
      magnitude; the gradient is -2b.
    - proj: (|b| - a.b / |a|) / sqrt(n), i.e. |b|(1 - cos(a, b)); a's direction
      only. |a| is floored at 0.1 |b|, below which proj acts like dot.
    - mn: the multinomial across the group's tracks at each position, on
      uncentered mapped values: sum_t (z_t + e) log(q_t / p_t), with q, p the
      target and pred shares of the group sum, e 1e-3 of the group's mean
      mapped value. Zero at pred = target; weighted by the group's target sum.

    center "iso" replaces the group mean subtracted from each track by a
    monotone function of the mean of the group's other tracks, so neither side
    keeps any function of the shared pattern (gain or bend) in its residual,
    and none of the track's own signal enters its center. Per side and track,
    the function is the isotonic fit of the track's mapped value on that
    leave-one-out mean, over
    running bin means (num_bins, log-spaced over the group's mapped range,
    decaying by iso_decay per training step), piecewise linear between bins.
    Each training step (grad enabled) updates the bins first; the fit carries
    no gradient. Empty bins hold the identity, at weight 1e-3 positions.

    Groups weigh equally: each group's loss is divided by its mapped variance
    (mse, dot), SD (proj) or mean (mn), from the table values under each
    track's histogram, averaged over the group. Inputs past a track's observed
    values clamp, as in qmap_tables, so they carry no gradient.

    Args:
        targets_df: targets table aligned with the output tracks.
        target_hist: per-track histograms of the stored targets.
        weight_range, weight_exp: position weights, as in PoissonMultinomialLoss.
        form: mse, dot, proj or mn.
        center: mean or iso (not with mn).
    """

    FORMS = ("mse", "dot", "proj", "mn")
    CENTERS = ("mean", "iso")

    def __init__(
        self,
        targets_df,
        target_hist,
        weight_range=1,
        weight_exp=4,
        group_min: int = 20,
        num_knots: int = 256,
        form: str = "mse",
        center: str = "mean",
        num_bins: int = 64,
        iso_decay: float = 0.999,
    ):
        super().__init__()
        if form not in self.FORMS:
            raise ValueError(f"qmap form {form!r} is not one of {self.FORMS}")
        if center not in self.CENTERS or (center == "iso" and form == "mn"):
            raise ValueError(f"qmap center {center!r} does not apply to form {form}")
        self.form, self.center, self.iso_decay = form, center, iso_decay
        self.weight_range, self.weight_exp = weight_range, weight_exp
        rep_pos, pair_pos = dataset.strand_collapse(targets_df)
        groups = dataset.target_groups(targets_df)[rep_pos]
        hist = np.asarray(target_hist)
        rep, pair, gid, xk, qk, var, avg, edges = [], [], [], [], [], [], [], []
        self.group_names = names = []
        for g in sorted(set(groups)):
            gi = groups == g
            if gi.sum() >= group_min:
                h = hist[rep_pos[gi]].astype(np.float64)
                tables = qmap_tables(hist[rep_pos[gi]]).astype(np.float64)
                x, q = qmap_knots(hist[rep_pos[gi]], num_knots, tables)
                edges.append(np.tile(iso_bins(h, tables, num_bins), (gi.sum(), 1)))
                mean = (h * tables).sum(1, keepdims=True) / h.sum(1, keepdims=True)
                v = ((h * (tables - mean) ** 2).sum(1) / h.sum(1)).mean()
                rep.append(rep_pos[gi]), pair.append(pair_pos[gi]), names.append(g)
                gid.append(np.full(gi.sum(), len(xk))), xk.append(x), qk.append(q)
                var.append(np.full(gi.sum(), v))
                avg.append(np.full(gi.sum(), mean.mean()))
        if not rep:
            raise ValueError(f"no target group has >= {group_min} tracks")
        # per-track weight 1 / (groups · group size · group mapped scale)
        var, avg = np.concatenate(var), np.concatenate(avg)
        scale = {"mse": var, "dot": var, "proj": np.sqrt(var), "mn": avg}[form]
        size = np.bincount(np.concatenate(gid))
        weight = np.divide(
            1,
            len(size) * size[np.concatenate(gid)] * scale,
            out=np.zeros_like(scale),
            where=scale > 0,
        )
        gid = torch.from_numpy(np.concatenate(gid))
        member = nn.functional.one_hot(gid).double()
        self.register_buffer("rep", torch.from_numpy(np.concatenate(rep)))
        self.register_buffer("pair", torch.from_numpy(np.concatenate(pair)))
        self.register_buffer("gid", gid)
        self.register_buffer("mean_op", (member / member.sum(0)).float())  # (Tq, G)
        self.register_buffer("xk", torch.from_numpy(np.concatenate(xk)).float())
        self.register_buffer("qk", torch.from_numpy(np.concatenate(qk)).float())
        self.register_buffer("track_weight", torch.from_numpy(weight).float())
        self.register_buffer(
            "eps", torch.from_numpy(1e-3 * avg).float().clamp_min(1e-20).view(-1, 1, 1)
        )
        self.register_buffer("position_weights", None)
        self.register_buffer("iso_pred", None)
        self.register_buffer("iso_target", None)
        if center == "iso":
            # bin sums of (w, w m, w z) per track, one set per side; prior: identity
            edges = torch.from_numpy(np.concatenate(edges))
            self.register_buffer("iso_edges", edges[:, 1:-1].float().contiguous())
            loo = 1 / (size[gid.numpy()] - 1.0)
            self.register_buffer("iso_loo", torch.from_numpy(loo).float().view(-1, 1, 1))
            mid = (edges[:, :-1] + edges[:, 1:]) / 2
            self.register_buffer("iso_prior", 1e-3 * torch.stack([mid**0, mid, mid]))
            self.register_buffer("iso_pred", torch.zeros_like(self.iso_prior))
            self.register_buffer("iso_target", torch.zeros_like(self.iso_prior))

    def _mapped(self, x):
        """(B, T, L) -> (Tq, B, L) qmap values of strand sums."""
        s = (x[:, self.rep] + x[:, self.pair]).transpose(0, 1)
        return qmap_apply(s.flatten(1), self.xk, self.qk).view(s.shape)

    def _group_mean(self, z):
        """(Tq, B, L) -> (Tq, B, L) each track's group mean at each position."""
        return torch.einsum("tg,tbl->gbl", self.mean_op, z)[self.gid]

    def _resid(self, z, stats):
        """(Tq, B, L) z minus its center: the group mean, or (iso) a monotone
        function of the mean of the group's other tracks."""
        m = self._group_mean(z)
        if self.center == "mean":
            return z - m
        m = m + (m - z) * self.iso_loo  # leave-one-out mean
        if torch.is_grad_enabled():  # training step: add the batch to the bins
            with torch.no_grad():
                w = self.position_weights.view(1, 1, -1).expand_as(z)
                v = torch.stack([w, w * m, w * z]).flatten(2)
                k = torch.searchsorted(self.iso_edges, m.flatten(1).contiguous())
                batch = v.new_zeros(stats.shape).scatter_add_(2, k.expand_as(v), v)
                stats.mul_(self.iso_decay).add_(batch)
        s = stats.detach() + self.iso_prior
        x, f = s[1] / s[0], isotonic(s[2] / s[0], s[0])
        h = qmap_apply(m.flatten(1), x.to(z.dtype), f.to(z.dtype), clamp=False)
        return z - h.view(z.shape)

    def per_track(self, zp, zy):
        """(Tq,) per-track loss of mapped preds zp and targets zy, (Tq, B, L)."""
        w = self.position_weights.view(1, 1, -1)
        n = zp.shape[1] * w.sum()

        def wsum(x):
            return (w * x).sum((1, 2))

        if self.form == "mn":
            e = self.eps
            log_q = torch.log((zy + e) / (self._group_mean(zy) + e))
            log_p = torch.log((zp + e) / (self._group_mean(zp) + e))
            return wsum((zy + e) * (log_q - log_p)) / n
        a, b = self._resid(zp, self.iso_pred), self._resid(zy, self.iso_target)
        if self.form == "mse":
            return wsum((a - b).pow(2)) / n
        if self.form == "dot":
            return wsum((a - b).pow(2) - a.pow(2)) / n
        bb = wsum(b.pow(2))
        aa = wsum(a.pow(2)).clamp_min((0.01 * bb).clamp_min(1e-20))
        return (bb.sqrt() - wsum(a * b) / aa.sqrt()) / n.sqrt()

    def forward(self, y_pred, y_true):
        if self.position_weights is None:
            self.register_buffer(
                "position_weights",
                position_weights(
                    y_true.shape[-1], self.weight_range, self.weight_exp, y_true.device
                ),
            )
        # fp32 throughout: the group mean is a matmul, which autocast would run in bf16
        with torch.autocast(y_true.device.type, enabled=False):
            with torch.no_grad():
                zy = self._mapped(y_true.float())
            zp = self._mapped(y_pred.float())
            return (self.track_weight * self.per_track(zp, zy)).sum()


class SpecPearsonCorrCoef:
    """Per-track specificity Pearson within target groups.

    For each group (dataset.target_groups) with at least ``group_min`` tracks
    after strand collapse: sum strand pairs, map preds and targets through each
    track's quantile-normalization table (qmap_tables on the dataset's
    whole-genome target histograms, SeqDataset.target_hist), regress the group
    mean at each position out of each track (its own slope and intercept), and
    correlate each track's pred and target residuals. Streaming state is the
    first and second moments of (pred, target, group-mean pred, group-mean
    target): per track for terms involving the track, per group otherwise.

    Args:
        targets_df: targets table aligned with the output tracks.
        target_hist: per-track histograms of the stored targets, or None.
        group_min: minimum tracks per group.

    ``groups`` maps group name to (rep, pair) track positions. compute()
    returns a per-track tensor with values at rep positions, NaN elsewhere.
    Without target_hist, ``enabled`` is False and nothing is scored.
    """

    def __init__(self, targets_df, target_hist, group_min: int = 20):
        self.num_targets = len(targets_df)
        rep_pos, pair_pos = dataset.strand_collapse(targets_df)
        rep_groups = dataset.target_groups(targets_df)[rep_pos]
        self.groups = {}
        for g in sorted(set(rep_groups)):
            gi = rep_groups == g
            if gi.sum() >= group_min:
                self.groups[g] = (rep_pos[gi], pair_pos[gi])

        self.enabled = target_hist is not None
        if not self.enabled:
            print("Warning: data lack target histograms; spec metric disabled.")
            return

        hist = np.asarray(target_hist)
        self.index, self.table = {}, {}
        for g, (rep, pair) in self.groups.items():
            self.index[g] = (torch.tensor(rep), torch.tensor(pair))
            # histograms are of the strand sum, stored at both partners
            self.table[g] = torch.from_numpy(qmap_tables(hist[rep]))
        self.reset()

    def fresh(self):
        """A new metric with zeroed state, sharing this one's groups and tables."""
        new = copy.copy(self)
        if self.enabled:
            new.index, new.table = dict(self.index), dict(self.table)
            new.reset()
        return new

    def to(self, device):
        if self.enabled:
            for g in self.groups:
                self.index[g] = tuple(ix.to(device) for ix in self.index[g])
                self.table[g] = self.table[g].to(device)
                self.track_sums[g] = self.track_sums[g].to(_accumulation_device(device))
                self.mean_sums[g] = self.mean_sums[g].to(_accumulation_device(device))
        return self

    def _map(self, x, g):
        """(N, T, L) -> (tracks, N*L) table values of the group's strand sums."""
        rep, pair = self.index[g]
        s = torch.nan_to_num(x[:, rep].float() + x[:, pair].float(), nan=0.0)
        bits = (s.clamp(0, 65504) + 0.0).half().view(torch.int16).long()
        return torch.gather(self.table[g], 1, bits.transpose(0, 1).flatten(1))

    @torch.no_grad()
    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        """preds, target: (N, T, L)."""
        if self.enabled:
            for g in self.groups:
                # Residual covariance subtracts large, nearly equal moments.
                device = self.track_sums[g].device
                zp = self._map(preds, g).to(device).double()  # (tracks, P)
                zy = self._map(target, g).to(device).double()
                mp, my = zp.mean(dim=0), zy.mean(dim=0)  # (P,)

                def total(x):
                    return x.sum(dim=-1, dtype=torch.float64)

                self.track_sums[g] += torch.stack(
                    [total(zp), total(zy), total(zp * zp), total(zy * zy)]
                    + [total(zp * zy), total(zp * mp), total(zp * my)]
                    + [total(zy * mp), total(zy * my)],
                    dim=-1,
                )
                self.mean_sums[g] += torch.stack(
                    [total(mp), total(my), total(mp * mp), total(my * my)]
                    + [total(mp * my)]
                )
                self.count[g] += zp.shape[1]

    def compute(self) -> torch.Tensor:
        spec = torch.full((self.num_targets,), float("nan"))
        if self.enabled:
            for g in self.groups:
                n = self.count[g]
                ts, ms = self.track_sums[g].cpu(), self.mean_sums[g].cpu()
                # assemble per-track sums over (pred, target, mean pred, mean target)
                s1 = torch.stack(
                    [ts[:, 0], ts[:, 1], ms[0].expand(len(ts)), ms[1].expand(len(ts))],
                    dim=-1,
                )
                s2 = torch.empty(len(ts), 4, 4, dtype=torch.float64)
                pairs = {
                    (0, 0): ts[:, 2],
                    (1, 1): ts[:, 3],
                    (0, 1): ts[:, 4],
                    (0, 2): ts[:, 5],
                    (0, 3): ts[:, 6],
                    (1, 2): ts[:, 7],
                    (1, 3): ts[:, 8],
                    (2, 2): ms[2],
                    (3, 3): ms[3],
                    (2, 3): ms[4],
                }
                for (a, b), v in pairs.items():
                    s2[:, a, b] = s2[:, b, a] = v
                cov = s2 / n - s1[:, :, None] * s1[:, None, :] / n**2
                # residuals of pred/target after regressing out their group mean
                u = torch.zeros(len(cov), 4, dtype=torch.float64)
                w = torch.zeros_like(u)
                u[:, 0] = w[:, 1] = 1
                # A constant group mean removes only the intercept.
                u[:, 2] = torch.where(cov[:, 2, 2] > 0, -cov[:, 0, 2] / cov[:, 2, 2], 0)
                w[:, 3] = torch.where(cov[:, 3, 3] > 0, -cov[:, 1, 3] / cov[:, 3, 3], 0)
                cuw = torch.einsum("ta,tab,tb->t", u, cov, w)
                cuu = torch.einsum("ta,tab,tb->t", u, cov, u)
                cww = torch.einsum("ta,tab,tb->t", w, cov, w)
                spec[self.index[g][0].cpu()] = (cuw / torch.sqrt(cuu * cww)).float()
        return spec

    def reset(self):
        if self.enabled:
            device = {g: _accumulation_device(t.device) for g, t in self.table.items()}
            self.track_sums = {
                g: torch.zeros(len(r), 9, dtype=torch.float64, device=device[g])
                for g, (r, _) in self.groups.items()
            }
            self.mean_sums = {
                g: torch.zeros(5, dtype=torch.float64, device=device[g])
                for g in self.groups
            }
            self.count = {g: 0 for g in self.groups}


def weighted_reduce(loss, target_weights, reduction):
    """Reduce a per-track loss, optionally weighting the tracks.

    Args:
        loss: B x T x ... unreduced loss.
        target_weights: optional (1, T) per-track weights, broadcast over any
          trailing dimensions.
        reduction: "mean", "sum", or "none".

    The "mean" reduction is the weighted mean, so the loss stays a per-track
    average and gradient clipping keeps its meaning across weightings.
    """
    if target_weights is not None:
        shape = target_weights.shape + (1,) * (loss.dim() - target_weights.dim())
        target_weights = target_weights.reshape(shape)
        weighted = loss * target_weights

        if reduction == "mean":
            denom = target_weights.sum() * (loss.numel() // target_weights.numel())
            return weighted.sum() / denom
        loss = weighted

    if reduction == "mean":
        # mean(), not sum()/numel(): the two are not bit-identical in half
        # precision, and the unweighted path must reproduce the plain reduction
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    elif reduction == "none":
        return loss
    else:
        raise ValueError(f"Invalid reduction mode: {reduction}")


class PoissonLoss(_Loss):
    """Poisson negative log likelihood, with optional per-track loss weights.

    Matches torch.nn.PoissonNLLLoss(log_input=False) when unweighted.
    """

    def __init__(self, epsilon: float = 1e-8, reduction: str = "mean"):
        super(PoissonLoss, self).__init__(reduction=reduction)
        self.epsilon = epsilon

    def forward(self, y_pred, y_true, target_weights=None):
        loss = nn.functional.poisson_nll_loss(
            y_pred, y_true, log_input=False, eps=self.epsilon, reduction="none"
        )
        return weighted_reduce(loss, target_weights, self.reduction)


def position_weights(seq_len, weight_range, weight_exp, device=None):
    """Symmetric position weights of shape (1, 1, L), normalized to peak at one."""
    if seq_len == 1 or weight_range == 1:
        return torch.ones((1, 1, seq_len), dtype=torch.float32, device=device)

    center = (seq_len - 1) / 2
    distance = (
        torch.arange(seq_len, dtype=torch.float32, device=device) - center
    ).abs()
    weights = torch.exp(-math.log(weight_range) * (distance / center) ** weight_exp)
    return (weights / weights.max()).view(1, 1, -1)


class PoissonMultinomialLoss(_Loss):
    """Poisson decomposition with multinomial specificity term."""

    def __init__(
        self,
        total_weight: float = 1,
        weight_range: float = 1,
        weight_exp: int = 4,
        epsilon: float = 1e-9,
        rescale: bool = False,
        reduction: str = "mean",
    ):
        super(PoissonMultinomialLoss, self).__init__(reduction=reduction)
        self.total_weight = total_weight
        self.weight_range = weight_range
        self.weight_exp = weight_exp
        self.epsilon = epsilon
        self.rescale = rescale
        self.register_buffer("position_weights", None)
        self.register_buffer("weights_sum", None)

    def _poisson(self, yt, yp):
        """Poisson loss, without mean reduction."""
        return yp - yt * torch.log(yp + self.epsilon)

    def _setup_position_weights(self, seq_len, device):
        """Construct position weights, again whenever the length changes."""
        if self.position_weights is None or self.position_weights.shape[-1] != seq_len:
            weights = position_weights(
                seq_len, self.weight_range, self.weight_exp, device
            )
            self.register_buffer("position_weights", weights)
            self.register_buffer("weights_sum", weights.sum())

    def forward(self, y_pred, y_true, target_weights=None):
        """Args:
        y_pred, y_true: B x T x L predictions and targets.
        target_weights: optional (1, T) per-track loss weights.
        """
        seq_len = y_true.shape[2]
        self._setup_position_weights(seq_len, y_true.device)

        # apply position weights
        y_true = y_true * self.position_weights
        y_pred = y_pred * self.position_weights

        # sum across lengths
        s_true = y_true.sum(dim=-1)  # B x T
        s_pred = y_pred.sum(dim=-1)  # B x T

        # total count poisson loss, mean across targets
        poisson_term = self._poisson(s_true, s_pred)  # B x T
        poisson_term /= self.weights_sum

        # add pred eps, and normalize to sum to one
        p_pred = y_pred + self.epsilon
        p_pred /= p_pred.sum(dim=-1, keepdim=True)

        # multinomial loss
        # pl_pred = torch.log(p_pred)  # B x T x L
        # multinomial_dot = -y_true * pl_pred  # B x T x L
        # multinomial_term = multinomial_dot.sum(dim=-1)  # B x T
        multinomial_term = -(y_true * torch.log(p_pred)).sum(dim=-1)
        multinomial_term /= self.weights_sum

        # normalize to scale of 1:1 term ratio
        loss_raw = self.total_weight * poisson_term + multinomial_term
        if self.rescale:
            loss = loss_raw * 2 / (1 + self.total_weight)
        else:
            loss = loss_raw

        return weighted_reduce(loss, target_weights, self.reduction)


def split_profile(
    sizes: list, split_exp: float, split_knee: int, split_step: float = 0
) -> list:
    """Split weights, one per tree level; sizes holds each level's parent block size in bins.

    Splits weigh 1 up to blocks of split_knee bins. Past the knee, weights fall by
    2^−split_exp per doubling of block size (power law), or, if split_step > 0, by
    split_step per doubling (linear in log size, floored at 0).
    """
    if split_step:
        return [
            max(0.0, 1 - split_step * max(0.0, math.log2(s / split_knee)))
            for s in sizes
        ]
    return [min(1.0, (s / split_knee) ** -split_exp) for s in sizes]


def tree_factors(seq_len: int) -> list:
    """Pooling factor per tree level: halve while even, then one m-way split of the rest."""
    if seq_len < 1:
        raise ValueError("tree length must be positive")
    factors = []
    while seq_len % 2 == 0:
        factors.append(2)
        seq_len //= 2
    return factors + ([seq_len] if seq_len > 1 else [])


class PoissonTreeLoss(PoissonMultinomialLoss):
    """Position-weighted Poisson over the binary tree of positional splits, weighted per level.

    loss = [t·P(window total) + Σ_k c_k·B_k] / Σw, where B_k is the multinomial NLL of
    the level-k splits and c_k = split_profile(...). A length 2^K'·m splits blocks into
    halves K' times, then the window into m blocks (tree_factors). Computed as
    Σ_ℓ a_ℓ·P_ℓ, P_ℓ the Poisson NLL sum-pooled to level ℓ's blocks:
    a_0 = c_1, a_ℓ = c_{ℓ+1} − c_ℓ, a_K = t − c_K. split_exp 0 gives
    PoissonMultinomialLoss(total_weight) up to a constant. split_step > 0 makes the
    profile linear in log block size and sets t to its next step (one more doubling),
    so every pooling past the knee gets the same coefficient −split_step; total_weight
    is then unused.
    """

    def __init__(
        self,
        total_weight: float = 1,
        split_exp: float = 0,
        split_knee: int = 1,
        weight_range: float = 1,
        weight_exp: int = 4,
        epsilon: float = 1e-9,
        reduction: str = "mean",
        split_step: float = 0,
    ):
        super().__init__(
            total_weight, weight_range, weight_exp, epsilon, reduction=reduction
        )
        if split_knee < 1 or split_knee & (split_knee - 1):
            raise ValueError("split_knee must be a power of two (bins)")
        self.split_exp = split_exp
        self.split_knee = split_knee
        self.split_step = split_step

    def forward(self, y_pred, y_true, target_weights=None):
        seq_len = y_true.shape[-1]
        factors = tree_factors(seq_len)
        self._setup_position_weights(seq_len, y_true.device)
        y_true = y_true * self.position_weights
        y_pred = y_pred * self.position_weights

        sizes = list(itertools.accumulate(factors, operator.mul))
        c = split_profile(sizes, self.split_exp, self.split_knee, self.split_step)
        t = self.total_weight
        if self.split_step:
            t = split_profile([2 * seq_len], 0, self.split_knee, self.split_step)[0]
        loss = 0
        for level, (a, b) in enumerate(itertools.pairwise([0, *c, t])):
            coef = b - a
            if level == 0 or coef != 0:
                loss = loss + coef * self._poisson(y_true, y_pred).sum(dim=-1)
            if level < len(factors):
                y_true = y_true.unflatten(-1, (-1, factors[level])).sum(dim=-1)
                y_pred = y_pred.unflatten(-1, (-1, factors[level])).sum(dim=-1)
        return weighted_reduce(loss / self.weights_sum, target_weights, self.reduction)


class DatasetMetrics:
    """Encapsulates all metrics for a single dataset (train or valid).

    Bundles loss, coverage metrics (r, r2, spec), and gene metrics (r_gene,
    r2_gene) with methods for update, compute, reset, and log formatting.

    Args:
        has_coverage: Whether dataset has coverage tracks.
        has_gene: Whether dataset has gene expression data.
        num_targets: Number of coverage targets (required if has_coverage).
        num_gene_targets: Number of gene targets (required if has_gene).
        device: Device to place metrics on.
        targets_df: Coverage targets table; enables per-group metrics when it
            matches num_targets.
        target_hist: Per-track histograms of the stored targets; enables spec.
        spec_group_min: Minimum tracks for a group to be scored.
        spec_like: Optional SpecPearsonCorrCoef whose groups and tables to share
            (replaces building them from targets_df/target_hist).
    """

    def __init__(
        self,
        has_coverage: bool,
        has_gene: bool,
        num_targets: int | None,
        num_gene_targets: int | None,
        device: str,
        targets_df=None,
        target_hist=None,
        spec_group_min: int = 20,
        spec_like=None,
    ):
        self.has_coverage = has_coverage
        self.has_gene = has_gene

        # Always have loss
        self.loss = Loss()

        # Coverage metrics
        self.spec = None
        if has_coverage and num_targets is not None:
            self.coverage = TrackMetrics(num_targets)
            if spec_like is not None:
                self.spec = spec_like.fresh()
            elif targets_df is not None and len(targets_df) == num_targets:
                self.spec = SpecPearsonCorrCoef(
                    targets_df, target_hist, spec_group_min
                ).to(device)
        else:
            self.coverage = None

        # Gene metrics
        if has_gene and num_gene_targets is not None:
            self.gene = TrackMetrics(num_gene_targets)
        else:
            self.gene = None

    def update(
        self,
        yh,
        y: torch.Tensor | None,
        yg: torch.Tensor | None,
        gene_presence: torch.Tensor | None,
        loss_val: torch.Tensor,
        batch_size: int,
    ):
        """Update all metrics for a batch.

        Args:
            yh: Model output with coverage and gene predictions.
            y: Coverage targets (can be None for gene-only).
            yg: Gene expression targets (can be None).
            gene_presence: Mask for valid genes (can be None).
            loss_val: Loss tensor for this batch.
            batch_size: Number of samples in batch.
        """
        self.loss.update(loss_val.item(), batch_size)

        # Coverage metrics
        if y is not None and yh.has_coverage and self.coverage is not None:
            self.coverage.update(yh.coverage, y)
            if self.spec is not None:
                self.spec.update(yh.coverage, y)

        # Gene metrics
        if yg is not None and self.gene is not None and yh.has_gene:
            self.gene.update(yh.gene, yg, gene_presence)

    def compute(self) -> dict:
        """Compute all metrics and return as a flat dict of floats.

        Keys loss, r, r2, r_gene, r2_gene are always present (None if not
        applicable). With per-group metrics: spec (mean over groups) and, per
        group g, r/g and r2/g (over all group tracks) and spec/g.
        """
        results = {"loss": self.loss.compute()}

        if self.coverage is not None:
            r, r2 = self.coverage.compute()
            results["r"] = r.nanmean().item()
            results["r2"] = r2.nanmean().item()
            if self.spec is not None:
                spec = self.spec.compute()
                for g, (rep, pair) in self.spec.groups.items():
                    tracks = np.union1d(rep, pair)
                    results[f"r/{g}"] = r[tracks].nanmean().item()
                    results[f"r2/{g}"] = r2[tracks].nanmean().item()
                    if self.spec.enabled:
                        results[f"spec/{g}"] = spec[rep].nanmean().item()
                spec_groups = [v for k, v in results.items() if k.startswith("spec/")]
                if spec_groups:
                    results["spec"] = float(np.mean(spec_groups))
        else:
            results["r"] = None
            results["r2"] = None

        if self.gene is not None:
            r, r2 = self.gene.compute()
            results["r_gene"] = r.nanmean().item()
            results["r2_gene"] = r2.nanmean().item()
        else:
            results["r_gene"] = None
            results["r2_gene"] = None

        return results

    def reset(self):
        """Reset all metrics."""
        self.loss.reset()
        if self.coverage is not None:
            self.coverage.reset()
        if self.spec is not None:
            self.spec.reset()
        if self.gene is not None:
            self.gene.reset()

    def format_log(self, prefix: str, results: dict = None) -> str:
        """Format summary metrics for logging.

        Args:
            prefix: Prefix for metric names (e.g., 'train' or 'valid').
            results: Pre-computed results dict. If None, calls compute().

        Returns:
            Formatted string like "train_loss: 0.12345 - train_r: 0.8765 - ..."
        """
        if results is None:
            results = self.compute()
        parts = [f"{prefix}_loss: {results['loss']:.5f}"]

        if results["r"] is not None:
            parts.append(f"{prefix}_r: {results['r']:.4f}")
            parts.append(f"{prefix}_r2: {results['r2']:.4f}")
        if "spec" in results:
            parts.append(f"{prefix}_spec: {results['spec']:.4f}")

        if results["r_gene"] is not None:
            parts.append(f"{prefix}_r_gene: {results['r_gene']:.4f}")
            parts.append(f"{prefix}_r2_gene: {results['r2_gene']:.4f}")

        return " - ".join(parts)


class _MaskedGeneLoss(_Loss):
    """Base class for gene expression losses with masking and reduction.

    Subclasses implement _element_loss(y_pred, y_true) for per-element loss.

    Args:
        reduction: Reduction method ('mean', 'sum', or 'none').
    """

    def __init__(self, reduction: str = "mean"):
        super().__init__(reduction=reduction)

    def _element_loss(self, y_pred, y_true):
        raise NotImplementedError

    def forward(self, y_pred, y_true, gene_presence=None, target_weights=None):
        """
        Args:
            y_pred: Predicted gene expression (B, num_gene_targets, max_genes)
            y_true: True gene expression (B, num_gene_targets, max_genes)
            gene_presence: Boolean mask for valid genes (B, max_genes)
            target_weights: optional (1, num_gene_targets) per-track loss weights.

        Returns:
            Loss value
        """
        loss = self._element_loss(y_pred, y_true)

        if gene_presence is not None:
            mask = gene_presence.unsqueeze(1)  # (B, 1, max_genes)
            loss = loss * mask
            counts = gene_presence.sum(dim=1, keepdim=True).clamp(min=1)  # (B, 1)
            loss = loss.sum(dim=2) / counts  # (B, num_gene_targets)
        else:
            loss = loss.mean(dim=2)  # (B, num_gene_targets)

        return weighted_reduce(loss, target_weights, self.reduction)


class GenePoissonLoss(_MaskedGeneLoss):
    """Poisson loss for gene expression prediction."""

    def __init__(self, epsilon: float = 1e-9, reduction: str = "mean"):
        super().__init__(reduction=reduction)
        self.epsilon = epsilon

    def _element_loss(self, y_pred, y_true):
        return y_pred - y_true * torch.log(y_pred + self.epsilon)


class GeneMSELoss(_MaskedGeneLoss):
    """MSE loss for gene expression prediction."""

    def _element_loss(self, y_pred, y_true):
        return (y_pred - y_true) ** 2
