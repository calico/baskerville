"""Consistency step: pull the genomic head's promoter-SNV effects toward the MPRA head's (self-distillation).

Joint MPRA + genomic models only (MPRA head attached after the conv tower). One step, run by the Trainer every
``every`` regular steps from epoch ``on_epoch`` on, as its own optimizer step:

1. ``windows`` training genes; per gene one ``WIN``-bp window drawn uniformly from its promoter window.
2. Teacher (live MPRA head, eval mode, no gradient, float32, forward/reverse-complement mean): exact ISM of the
   window in the DREAM plasmid (as follow-up/spurious-correlation/01_promoter-ism/07_ism_mpra_head.py):
   dm[i, b] = pred(variant) - pred(reference).
3. Sample ``snvs`` positions without replacement, p_i ~ (m_i / max m)^beta + eps with m_i = max_b |dm[i, b]|
   (``uniform``: p_i equal); masked (eQTL-benchmark) positions are never drawn. One random alternative base per
   position.
4. Student (genomic path, eval mode): reference + sampled variants of the native 16,384-bp input, one random
   +-1 bp shift and strand per window; readout = mean over T0 tracks of log2(sum exon-bin coverage + 1);
   dg = g(alt) - g(ref). The conv tower (trunk blocks 0..mpra_attach_after) runs under no_grad, so only the later
   trunk blocks (Hydra) and the genomic heads get gradients.
5. loss = lam_eff * mean_i( w_i * softplus(-kappa * sign(dm_i) * dg_i) ),
   w_i = |dm_i| / scale_dm (EMA of mean |dm| over all ISM values, detached), kappa = 2 / dg_scale (fixed).
6. optimizer.zero_grad(set_to_none=True); backward; clip (student parameters); optimizer.step(). No scheduler step.
   Every non-student parameter must have grad None (AdamW then skips it: no momentum or weight-decay update).

Options (defaults keep the behaviour above): loss corr | mse | corr_w (1 - mean over windows of the per-window
Pearson r; corr_w_weight student_sd: windows weighted by the detached student spread ||dg_w - mean||); teacher "sampled" (uniform sampling + corr/corr_w only: the MPRA head scores only reference + sampled SNVs,
no full ISM, no scale_dm); mask False (masked positions may be drawn); ramp_from_zero (lam_eff = lam * min(1,
(epoch - on_epoch) / ramp_epochs)).

Input file (follow-up/consistency_loss/code/03_prepare_data.py): gene, split (0 train / 1 valid), strand, seq
(16,386 codes 0-4, genomic strand, 1 extra base per side), win_off, win_len, exon_bins, mask, t0_index, t0_clip_soft.
"""

import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from baskerville import blocks
from baskerville.scripts.hound_data_mpra import LEFT_ADAPTER, PLASMID, preprocess_seq

WIN = 80
MPRA_LEN = 150
RIGHT_ADAPTER = "GGTTACGGCTGTT"
_ins = PLASMID.find("N" * 80)
MPRA_CTX = PLASMID[_ins - MPRA_LEN : _ins]
CODE = np.full(256, 4, dtype=np.int64)
for _i, _c in enumerate("ACGT"):
    CODE[ord(_c)] = _i

DEFAULTS = {
    "on_epoch": 50,  # first epoch with consistency steps
    "ramp_epochs": 25,  # lam_eff rises linearly over these epochs, then = lam
    "every": 20,  # one consistency step after every `every` regular steps
    "windows": 4,  # genes (windows) per step
    "snvs": 16,  # sampled positions per window
    "beta": 1.5,
    "eps": 0.05,
    "uniform": False,
    "loss": "sign",  # sign (weighted softplus sign loss) | corr (1 - within-window-centred Pearson r) | mse
    #                  | corr_w (1 - mean over windows of the per-window Pearson r)
    "corr_w_weight": "none",  # corr_w: none (plain mean of r_w) | student_sd (weights ||dg_w - mean||, detached)
    "teacher": "full",  # full (exact ISM of the whole window) | sampled (score only reference + sampled SNVs; uniform)
    "mask": True,  # never draw masked (eQTL-benchmark) positions
    "ramp_from_zero": False,  # True: lam_eff = lam * min(1, (epoch - on_epoch) / ramp_epochs) (0 at on_epoch)
    "weighted": True,  # sign loss: w_i = |dm_i| / scale_dm (False: w_i = 1)
    "s_m": None,  # mse: dm scale; loss = mean((dg / dg_scale - dm / s_m)^2)
    "lam": 1.0,
    "dg_scale": None,  # required: kappa = 2 / dg_scale
    "ema": 0.99,  # scale_dm EMA decay per step
    "warmup_windows": 200,  # teacher-only windows to initialise scale_dm
    "student_dtype": "float32",  # float32 | bfloat16 (autocast of the student pass)
    "shift": True,
    "rc": True,
    "norm_group_mpra": 0,
    "norm_group_genomic": 1,
}


def mpra_template(insert_codes_list):
    """(n, WIN) gene-orientation codes -> (n, MPRA_LEN) codes of the DREAM-plasmid input (as preprocess_seq)."""
    pre = MPRA_CTX[-(MPRA_LEN - WIN - len(RIGHT_ADAPTER)) :]
    pre_c = CODE[np.frombuffer(pre.upper().encode(), dtype=np.uint8)]
    suf_c = CODE[np.frombuffer(RIGHT_ADAPTER.encode(), dtype=np.uint8)]
    n = len(insert_codes_list)
    return np.concatenate([np.tile(pre_c, (n, 1)), insert_codes_list, np.tile(suf_c, (n, 1))], axis=1)


def check_template():
    """The code-level MPRA input equals preprocess_seq on the string (sanity check, cheap)."""
    rng = np.random.default_rng(0)
    ins = rng.integers(0, 4, WIN)
    s = "".join("ACGT"[c] for c in ins)
    ref = preprocess_seq(LEFT_ADAPTER + s + RIGHT_ADAPTER, MPRA_CTX, MPRA_LEN).upper()
    got = "".join("ACGTN"[c] for c in mpra_template(ins[None])[0])
    assert got == ref, "MPRA template differs from preprocess_seq"


def onehot(codes, device):
    """(B, L) int codes 0-4 -> (B, 4, L) float32 one-hot (N = all zero)."""
    x = F.one_hot(torch.as_tensor(codes, device=device), 5)[..., :4]
    return x.permute(0, 2, 1).float().contiguous()


class ConsistencyStep:
    def __init__(self, model, cfg, seed, device, out_dir=None, log_every_epoch=True):
        """model: SeqNNMod (uncompiled). cfg: dict (see DEFAULTS; 'data' and 'dg_scale' required)."""
        self.cfg = dict(DEFAULTS)
        self.cfg.update(cfg)
        assert self.cfg["loss"] in ("sign", "corr", "mse", "corr_w"), f"consistency: unknown loss {self.cfg['loss']!r}"
        assert self.cfg["loss"] != "sign" or self.cfg["dg_scale"], "consistency: sign loss needs dg_scale"
        assert self.cfg["corr_w_weight"] in ("none", "student_sd"), "consistency: corr_w_weight none | student_sd"
        assert self.cfg["teacher"] in ("full", "sampled"), f"consistency: unknown teacher {self.cfg['teacher']!r}"
        assert self.cfg["teacher"] == "full" or (self.cfg["uniform"] and self.cfg["loss"] in ("corr", "corr_w")), (
            "consistency: teacher 'sampled' needs uniform sampling and a scale-free loss (corr / corr_w)"
        )
        assert self.cfg["loss"] != "mse" or self.cfg["s_m"], "consistency: mse loss needs s_m"
        self.model = model
        self.device = device
        self.seed = 0 if seed is None else int(seed)
        self.out_dir = out_dir
        assert model.mpra_head is not None, "consistency step needs a model with an MPRA head"
        self.attach = model.mpra_attach_after
        for bi in range(len(model.trunk)):
            flags = blocks.name_flag[model.trunk_def[bi]["name"]]
            assert blocks.CONV_REP_FLAG not in flags and blocks.CONV_REPS_FLAG not in flags, (
                "consistency step assumes no U-Net blocks (tower skips would bypass the no_grad cut)"
            )
        check_template()

        d = np.load(self.cfg["data"])
        self.data = {k: d[k] for k in d.files}
        self.train_idx = np.nonzero(self.data["split"] == 0)[0]
        self.t0 = torch.as_tensor(self.data["t0_index"], device=device)
        self.t0_cs = torch.as_tensor(self.data["t0_clip_soft"], device=device)[None, :, None]
        self.exon = torch.as_tensor(self.data["exon_bins"], device=device)

        # student = trunk blocks after the MPRA attach point + genomic heads; everything else must stay untouched
        student = set()
        for bi in range(self.attach + 1, len(model.trunk)):
            student |= {id(p) for p in model.trunk[bi].parameters()}
        for heads in (model.heads_cov, model.heads_gene):
            if heads is not None:
                for h in heads:
                    if h is not None:
                        student |= {id(p) for p in h.parameters()}
        self.student_params = [p for p in model.parameters() if id(p) in student]
        self.other_params = [p for p in model.parameters() if id(p) not in student]

        self.scale_dm = None
        self.rng = np.random.default_rng([self.seed, 0, 7])
        self.rows = []
        self.log_file = None if out_dir is None else os.path.join(out_dir, "consistency.tsv")
        self.norm_file = None if out_dir is None else os.path.join(out_dir, "grad_norms.tsv")
        self.reg_norms = {}  # dataset index -> list of pre-clip student-gradient norms of regular steps
        self.dtype = getattr(torch, self.cfg["student_dtype"])

    # ---- schedule ------------------------------------------------------------------------------------------------
    def set_epoch(self, ei):
        self.rng = np.random.default_rng([self.seed, ei, 7])

    def lam_eff(self, ei):
        c = self.cfg
        if ei < c["on_epoch"]:
            return 0.0
        if c["ramp_from_zero"]:
            return c["lam"] * min(1.0, (ei - c["on_epoch"]) / c["ramp_epochs"]) if c["ramp_epochs"] > 0 else c["lam"]
        return c["lam"] * min(1.0, (ei - c["on_epoch"] + 1) / (c["ramp_epochs"] + 1))

    def due(self, ei, batch_i):
        """batch_i: number of regular steps done in this epoch."""
        # lam_eff > 0: no step at lam 0 (ramp_from_zero epoch on_epoch) -- an AdamW step with zero gradients still
        # applies momentum and weight decay
        return ei >= self.cfg["on_epoch"] and batch_i % self.cfg["every"] == 0 and self.lam_eff(ei) > 0

    # ---- teacher -------------------------------------------------------------------------------------------------
    def gene_window(self, gi):
        """Gene-orientation codes of gene gi's promoter window."""
        d = self.data
        L, o = int(d["win_len"][gi]), int(d["win_off"][gi])
        w = d["seq"][gi][1 + o : 1 + o + L].astype(np.int64)
        if d["strand"][gi] < 0:
            w = np.where(w < 4, 3 - w, 4)[::-1].copy()
        return w

    @torch.no_grad()
    def teacher_ism(self, inserts):
        """inserts: (n, WIN) gene-orientation codes -> dm (n, WIN, 4) float32 numpy, 0 at the reference base."""
        n = len(inserts)
        var = np.repeat(inserts[:, None, :], 1 + WIN * 4, axis=1)  # (n, 1 + WIN*4, WIN); slot 0 = reference
        pos = np.repeat(np.arange(WIN), 4)
        base = np.tile(np.arange(4), WIN)
        var[:, 1 + np.arange(WIN * 4), pos] = base[None, :]
        codes = mpra_template(var.reshape(-1, WIN))
        x = onehot(codes, self.device)
        m = self.model
        with torch.autocast(device_type=self.device.type, enabled=False):
            y = m(x, di=self.cfg["norm_group_mpra"], task="mpra").mpra.reshape(-1)
            y_rc = m(x.flip([1, 2]), di=self.cfg["norm_group_mpra"], task="mpra").mpra.reshape(-1)
        y = (0.5 * (y + y_rc)).float().reshape(n, 1 + WIN * 4).cpu().numpy()
        dm = (y[:, 1:] - y[:, :1]).reshape(n, WIN, 4)
        dm[np.arange(n)[:, None], np.arange(WIN)[None, :], inserts] = 0.0  # reference base (no-op variant)
        return dm

    @torch.no_grad()
    def teacher_snv(self, inserts, sel):
        """inserts (n, WIN) gene-orientation codes, sel [(pos, alt), ...] per window -> dm of the sampled SNVs
        (concatenated in window order, float32 numpy): reference + variants only, forward/reverse-complement mean."""
        var, ref_i = [], []
        for w, (pos, alt) in enumerate(sel):
            b = np.repeat(inserts[w][None], 1 + len(pos), axis=0)
            b[1 + np.arange(len(pos)), pos] = alt
            ref_i.append(sum(len(v) for v in var))
            var.append(b)
        x = onehot(mpra_template(np.concatenate(var)), self.device)
        m = self.model
        with torch.autocast(device_type=self.device.type, enabled=False):
            y = m(x, di=self.cfg["norm_group_mpra"], task="mpra").mpra.reshape(-1)
            y_rc = m(x.flip([1, 2]), di=self.cfg["norm_group_mpra"], task="mpra").mpra.reshape(-1)
        y = (0.5 * (y + y_rc)).float().cpu().numpy()
        return np.concatenate([y[i0 + 1 : i0 + 1 + len(p)] - y[i0] for i0, (p, _) in zip(ref_i, sel)]).astype(np.float32)

    def sample_uniform(self, rng, mask_w, inserts_w):
        """One window, no teacher values: snvs distinct uniform positions (masked excluded if cfg mask), 1 random alt."""
        ok = np.ones(WIN, dtype=bool)
        if self.cfg["mask"]:
            ok &= ~mask_w
        k = min(self.cfg["snvs"], int(ok.sum()))
        pos = rng.choice(np.nonzero(ok)[0], k, replace=False)
        alt = np.array([rng.choice([b for b in range(4) if b != inserts_w[i]]) for i in pos])
        return pos, alt

    def draw_windows(self, rng, n):
        genes = rng.choice(self.train_idx, n, replace=False)
        starts = np.array([rng.integers(0, int(self.data["win_len"][g]) - WIN + 1) for g in genes])
        inserts = np.stack([self.gene_window(g)[s : s + WIN] for g, s in zip(genes, starts)])
        return genes, starts, inserts

    def warmup(self):
        rng = np.random.default_rng([self.seed, 999_999])
        vals, left = [], self.cfg["warmup_windows"]
        while left > 0:
            n = min(16, left)
            _, _, ins = self.draw_windows(rng, n)
            dm = self.teacher_ism(ins)
            vals.append(np.abs(dm).reshape(n, -1).sum(1) / (WIN * 3))  # mean over the 3 alternatives per position
            left -= n
        self.scale_dm = float(np.concatenate(vals).mean())

    # ---- sampling ------------------------------------------------------------------------------------------------
    def sample(self, rng, dm, mask_w, inserts_w):
        """One window: returns (positions, alt bases, dm values) of the sampled SNVs (gene orientation)."""
        c = self.cfg
        m = np.abs(dm).max(1)
        if c["uniform"]:
            p = np.ones(WIN)
        else:
            p = (m / max(m.max(), 1e-12)) ** c["beta"] + c["eps"]
        if c["mask"]:
            p[mask_w] = 0.0
        k = min(c["snvs"], int((p > 0).sum()))
        pos = rng.choice(WIN, k, replace=False, p=p / p.sum())
        alt = np.array([rng.choice([b for b in range(4) if b != inserts_w[i]]) for i in pos])
        return pos, alt, dm[pos, alt]

    # ---- student -------------------------------------------------------------------------------------------------
    def student_forward(self, x):
        """Genomic path with the conv tower (blocks 0..attach) under no_grad -> T0 coverage (B, T0, bins)."""
        m = self.model
        ng = self.cfg["norm_group_genomic"]
        conv_reprs = []
        for bi, block in enumerate(m.trunk):
            flags = blocks.name_flag[m.trunk_def[bi]["name"]]
            with torch.set_grad_enabled(bi > self.attach):
                if blocks.SPECIES_ARG_FLAG in flags and blocks.CONV_RET_FLAG in flags:
                    x, crs = block(x, ng)
                    conv_reprs += crs
                elif blocks.SPECIES_ARG_FLAG in flags:
                    x = block(x, ng)
                else:
                    x = block(x)
        y = m.heads_cov[0](x)
        if m.output_slice is not None:
            y = y[:, m.output_slice, :]
        return y[:, self.t0, :]

    def readout(self, cov, exon):
        """cov (B, T0, bins) float32, exon (B, bins) bool -> (B,) mean over T0 of log2(sum exon coverage + 1)."""
        cs = self.t0_cs
        cov = torch.where(cov > cs, cs - 1 + (cov - cs + 1) ** 2, cov)  # untransform clip_soft (sum, scale 1)
        s = (cov * exon[:, None, :]).sum(-1)
        return torch.log2(s + 1).mean(-1)

    def student_inputs(self, rng, genes, starts, sel, force_rc=None):
        """Reference + variants per window, genomic strand, with shift/strand. Returns codes, rc flags, exon, index."""
        d = self.data
        codes, rcs, exon, owner = [], [], [], []
        for w, (gi, s0, (pos, alt, _)) in enumerate(zip(genes, starts, sel)):
            sh = int(rng.integers(-1, 2)) if self.cfg["shift"] else 0
            rc = bool(rng.integers(0, 2)) if self.cfg["rc"] else False
            if force_rc is not None:
                rc = force_rc
            ref = d["seq"][gi][1 + sh : 1 + sh + 16384].astype(np.int64)
            L, o, plus = int(d["win_len"][gi]), int(d["win_off"][gi]) - sh, d["strand"][gi] > 0
            block = np.repeat(ref[None], 1 + len(pos), axis=0)
            for j, (i, b) in enumerate(zip(pos, alt)):
                wi = s0 + i  # position in the gene-orientation promoter window
                gp = o + (wi if plus else L - 1 - wi)
                block[1 + j, gp] = b if plus else 3 - b
            codes.append(block)
            rcs += [rc] * len(block)
            exon += [gi] * len(block)
            owner += [w] * len(block)
        return np.concatenate(codes), np.array(rcs), np.array(exon), np.array(owner)

    def student_dg(self, rng, genes, starts, sel, force_rc=None):
        codes, rcs, exon_gi, owner = self.student_inputs(rng, genes, starts, sel, force_rc)
        x = onehot(codes, self.device)
        rc_t = torch.as_tensor(rcs, device=self.device)
        x = torch.where(rc_t[:, None, None], x.flip([1, 2]), x)
        with torch.autocast(device_type=self.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32):
            cov = self.student_forward(x)
        cov = cov.float()
        cov = torch.where(rc_t[:, None, None], cov.flip(-1), cov)  # T0 tracks are unstranded (strand pair = self)
        g = self.readout(cov, self.exon[torch.as_tensor(exon_gi, device=self.device)])
        dg, i0 = [], 0
        for w in range(len(genes)):
            n = int((owner == w).sum())
            dg.append(g[i0 + 1 : i0 + n] - g[i0])
            i0 += n
        return torch.cat(dg)

    # ---- one step ------------------------------------------------------------------------------------------------
    def compute(self, rng, lam):
        """Teacher + sampling + student + loss (no backward). Returns loss tensor, dm (numpy), dg (tensor)."""
        c = self.cfg
        genes, starts, inserts = self.draw_windows(rng, c["windows"])
        if c["teacher"] == "sampled":
            pa = [self.sample_uniform(rng, self.data["mask"][gi][starts[w] : starts[w] + WIN], inserts[w])
                  for w, gi in enumerate(genes)]
            dm = self.teacher_snv(inserts, pa)
            sizes = [len(p) for p, _ in pa]
            sel, i0 = [], 0
            for (p, a), n in zip(pa, sizes):
                sel.append((p, a, dm[i0 : i0 + n]))
                i0 += n
            dg = self.student_dg(rng, genes, starts, sel)
            loss_raw = self.loss_fn(torch.as_tensor(dm, device=self.device), dg, sizes)
            return lam * loss_raw, loss_raw, dm, dg, float("nan")
        dm_all = self.teacher_ism(inserts)
        sel = []
        for w, gi in enumerate(genes):
            mask_w = self.data["mask"][gi][starts[w] : starts[w] + WIN]
            sel.append(self.sample(rng, dm_all[w], mask_w, inserts[w]))
        # scale_dm EMA from all ISM values of this step (not only the sampled ones)
        step_mean = float(np.abs(dm_all).sum() / (len(genes) * WIN * 3))
        if self.scale_dm is None:
            self.warmup()
        self.scale_dm = c["ema"] * self.scale_dm + (1 - c["ema"]) * step_mean
        dm = np.concatenate([s[2] for s in sel]).astype(np.float32)
        dg = self.student_dg(rng, genes, starts, sel)
        dm_t = torch.as_tensor(dm, device=self.device)
        loss_raw = self.loss_fn(dm_t, dg, [len(s[0]) for s in sel])
        return lam * loss_raw, loss_raw, dm, dg, step_mean

    def compute_backward(self, rng, lam):
        """corr_w, sampled teacher: compute() + backward, one window at a time (peak student memory = 1 window of
        1 + snvs inputs). Exact: the per-window terms are additive and the student_sd weights are detached, so the
        gradient of sum_w v_w (1 - r_w) / sum_w v_w is accumulated per window and divided by sum_w v_w at the end
        (v_w = 1 for plain). Same rng draws in the same order as compute(). Returns loss_raw (float), dm, dg."""
        c = self.cfg
        assert c["loss"] == "corr_w" and c["teacher"] == "sampled"
        genes, starts, inserts = self.draw_windows(rng, c["windows"])
        pa = [self.sample_uniform(rng, self.data["mask"][gi][starts[w] : starts[w] + WIN], inserts[w])
              for w, gi in enumerate(genes)]
        dm = self.teacher_snv(inserts, pa)
        sel, i0 = [], 0
        for p, a in pa:
            sel.append((p, a, dm[i0 : i0 + len(p)]))
            i0 += len(p)
        num, den, dgs = 0.0, 0.0, []
        for w in range(len(genes)):
            dg_w = self.student_dg(rng, genes[w : w + 1], starts[w : w + 1], sel[w : w + 1])
            x = torch.as_tensor(sel[w][2], device=self.device)
            x, y = x - x.mean(), dg_w - dg_w.mean()
            r = (x * y).sum() / (x.norm() * y.norm() + 1e-12)
            v = float(y.norm()) if c["corr_w_weight"] == "student_sd" else 1.0
            (lam * v * (1.0 - r)).backward()
            num += v * (1.0 - float(r))
            den += v
            dgs.append(dg_w.detach())
        for q in self.student_params:
            if q.grad is not None:
                q.grad.div_(den + 1e-12)
        return num / (den + 1e-12), dm, torch.cat(dgs)

    def loss_fn(self, dm_t, dg, sizes):
        """Unscaled consistency loss. sizes = sampled SNVs per window (dm_t, dg concatenated in window order)."""
        c = self.cfg
        if c["loss"] == "sign":
            w = dm_t.abs() / self.scale_dm if c["weighted"] else torch.ones_like(dm_t)
            kappa = 2.0 / c["dg_scale"]
            return (w * F.softplus(-kappa * torch.sign(dm_t) * dg)).mean()
        if c["loss"] == "mse":
            return ((dg / c["dg_scale"] - dm_t / c["s_m"]) ** 2).mean()
        if c["loss"] == "corr":
            # 1 - Pearson r over the step's SNVs, each window centred on its own mean (between-window offsets ignored)
            a = torch.cat([x - x.mean() for x in dm_t.split(sizes)])
            b = torch.cat([x - x.mean() for x in dg.split(sizes)])
            return 1.0 - (a * b).sum() / (a.norm() * b.norm() + 1e-12)
        if c["loss"] == "corr_w":
            # 1 - mean over windows of the per-window Pearson r (each window's scale and offset are free).
            # student_sd: window weights s_w = ||dg_w - mean|| (detached), sum_w s_w (1 - r_w) / sum_w s_w; this cancels
            # the 1/||dg_w - mean|| factor of the r gradient, so every window gets the same push size.
            rs, ws = [], []
            for x, y in zip(dm_t.split(sizes), dg.split(sizes)):
                x, y = x - x.mean(), y - y.mean()
                rs.append((x * y).sum() / (x.norm() * y.norm() + 1e-12))
                ws.append(y.norm().detach())
            rs = torch.stack(rs)
            if c["corr_w_weight"] == "student_sd":
                w = torch.stack(ws)
                return ((w * (1.0 - rs)).sum() / (w.sum() + 1e-12))
            return 1.0 - rs.mean()
        raise ValueError(f"unknown consistency loss {c['loss']!r}")

    def step(self, ei, batch_i, optimizer, clipnorm):
        t0 = time.time()
        lam = self.lam_eff(ei)
        was_training = self.model.training
        self.model.eval()
        optimizer.zero_grad(set_to_none=True)
        if self.cfg["loss"] == "corr_w" and self.cfg["teacher"] == "sampled":
            loss_raw, dm, dg = self.compute_backward(self.rng, lam)  # backward done, per window
            loss, step_mean = lam * loss_raw, float("nan")
        else:
            loss, loss_raw, dm, dg, step_mean = self.compute(self.rng, lam)
            loss.backward()
        bad = [p for p in self.other_params if p.grad is not None]
        assert not bad, f"consistency step: {len(bad)} non-student parameters got gradients"
        gnorm = torch.nn.utils.clip_grad_norm_(self.student_params, max_norm=clipnorm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        self.model.train(was_training)
        dgn = dg.detach().float().cpu().numpy()
        w = np.abs(dm)  # |dm|-weighted sign agreement (scale_dm cancels in the ratio)
        agree = float((w * (np.sign(dgn) == np.sign(dm))).sum() / max(w.sum(), 1e-12))
        self.rows.append(
            dict(epoch=ei, batch=batch_i, lam=lam, loss_raw=float(loss_raw), loss=float(loss), wagree=agree,
                 grad_norm=float(gnorm), scale_dm=float("nan") if self.scale_dm is None else self.scale_dm, step_dm_mean=step_mean,
                 dg_sd=float(dgn.std()), dg_absmean=float(np.abs(dgn).mean()), seconds=time.time() - t0)
        )

    @torch.no_grad()
    def record_regular_norm(self, di):
        """Pre-clip gradient norm on the student parameters after a regular step's backward (dataset di)."""
        g = [p.grad.detach().float().norm() for p in self.student_params if p.grad is not None]
        self.reg_norms.setdefault(int(di), []).append(float(torch.stack(g).norm()) if g else 0.0)

    def flush_norms(self, ei):
        """Per-epoch mean pre-clip student-gradient norms: regular steps per dataset, consistency steps."""
        if self.norm_file is None:
            self.reg_norms = {}
            return
        cons = [r["grad_norm"] for r in self.rows]
        new = not os.path.exists(self.norm_file)
        with open(self.norm_file, "a") as f:
            if new:
                f.write("epoch\tdataset\tn\tmean_norm\tmedian_norm\n")
            for di, v in sorted(self.reg_norms.items()):
                f.write(f"{ei}\t{di}\t{len(v)}\t{np.mean(v):.6g}\t{np.median(v):.6g}\n")
            if cons:
                f.write(f"{ei}\tconsistency\t{len(cons)}\t{np.mean(cons):.6g}\t{np.median(cons):.6g}\n")
        self.reg_norms = {}

    def flush(self):
        if self.log_file is None or not self.rows:
            self.rows = []
            return
        new = not os.path.exists(self.log_file)
        with open(self.log_file, "a") as f:
            cols = list(self.rows[0].keys())
            if new:
                f.write("\t".join(cols) + "\n")
            for r in self.rows:
                f.write("\t".join(f"{r[c]:.6g}" if isinstance(r[c], float) else str(r[c]) for c in cols) + "\n")
        self.rows = []
