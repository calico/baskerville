"""Consistency step: pull the genomic head's promoter-SNV effects toward the MPRA head's (self-distillation).

Joint MPRA + genomic models only (MPRA head attached after the conv tower). One step, run by the Trainer every
``EVERY`` regular steps from epoch 0, as its own optimizer step:

1. ``WINDOWS`` training genes; per gene one ``WIN``-bp window drawn uniformly from its promoter window.
2. Sample ``snvs`` positions per window uniformly without replacement (one random alternative base per position;
   eQTL-benchmark positions are not protected -- the loss never looks at effect sizes, only at whether the two
   heads agree, so there is nothing to leak).
3. Teacher (live MPRA head, eval mode, no gradient, float32, forward/reverse-complement mean): score the reference
   and the sampled variants in the DREAM plasmid (as follow-up/spurious-correlation/01_promoter-ism/07_ism_mpra_head.py):
   dm = pred(variant) - pred(reference).
4. Student (genomic path, eval mode): reference + the same variants of the native 16,384-bp input, one random
   strand per window; readout = mean over T0 tracks of log2(sum exon-bin coverage + 1); dg = g(alt) - g(ref). The
   conv tower (trunk blocks 0..mpra_attach_after) runs under no_grad, so only the later trunk blocks (Hydra) and
   the genomic heads get gradients.
5. Per window, centre dm and dg on their own mean and take their Pearson r; loss = mean over windows of (1 - r),
   scaled by lam_eff; backward one window at a time (peak student memory = one window's 1 + snvs inputs; exact,
   since the per-window terms are additive).
6. optimizer.zero_grad(set_to_none=True); backward; clip (student parameters); optimizer.step(). No scheduler step.
   Every non-student parameter must have grad None (AdamW then skips it: no momentum or weight-decay update).

lam_eff(epoch) ramps linearly from 0 to ``lam`` over the first ``RAMP_EPOCHS`` epochs (no step while lam_eff is 0:
an AdamW step with zero gradient still applies momentum and weight decay).

Config: {"data": path (required), "lam": dose (required), "snvs": sampled positions per window (default 32)}. These
two (lam, snvs) are the only knobs ever varied across consistency_loss_2 runs; everything else (loss shape, teacher
sampling, schedule, augmentation) was frozen from the first run and is fixed here rather than configurable. Earlier
phase-1/early-phase-2 code additionally supported: loss variants "sign"/"mse" (vs. the window Pearson r used here),
a full-ISM teacher with importance-weighted sampling and an EMA-calibrated scale, and a "student_sd" window
weighting (tested in the lambda-dose-equivalent ablation, found not to help) -- see baskerville-public history up
to cd66436 and follow-up/consistency_loss_2/code/{01_calibrate,05_check_window_backward,06_check_batch_dependence}.py
(one-time setup checks against that older code; not rerunnable against this simplified module).

``teacher_ism`` (full-window ISM) and ``student_dg``/``student_inputs`` with a ``force_rc`` override are kept beyond
what training uses: follow-up/consistency_loss_2/code/10_v2_sign_agreement.py reuses them directly (no training, no
gradients) for the V2 per-window sign-agreement evaluation metric used throughout model selection.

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

# Fixed since the first consistency_loss_2 run (never varied; see module docstring).
ON_EPOCH = 0  # first epoch with consistency steps
RAMP_EPOCHS = 100  # lam_eff rises linearly over these epochs, then = lam
EVERY = 20  # one consistency step after every `EVERY` regular steps
WINDOWS = 4  # genes (windows) per step
NORM_GROUP_MPRA = 0
NORM_GROUP_GENOMIC = 1

DEFAULTS = {"snvs": 32}  # "data" and "lam" are required, no default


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
    def __init__(self, model, cfg, seed, device, out_dir=None):
        """model: SeqNNMod (uncompiled). cfg: {"data": path, "lam": dose, "snvs": int (default 32)}."""
        self.cfg = {**DEFAULTS, **cfg}
        unknown = set(self.cfg) - {"data", "lam", "snvs"}
        assert not unknown, f"consistency: unknown cfg keys {unknown} (only data / lam / snvs are knobs)"
        assert "data" in self.cfg, "consistency: cfg needs 'data'"  # 'lam' is only needed for training (lam_eff)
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

        self.rng = np.random.default_rng([self.seed, 0, 7])
        self.rows = []
        self.log_file = None if out_dir is None else os.path.join(out_dir, "consistency.tsv")
        self.norm_file = None if out_dir is None else os.path.join(out_dir, "grad_norms.tsv")
        self.reg_norms = {}  # dataset index -> list of pre-clip student-gradient norms of regular steps

    # ---- schedule ------------------------------------------------------------------------------------------------
    def set_epoch(self, ei):
        self.rng = np.random.default_rng([self.seed, ei, 7])

    def lam_eff(self, ei):
        assert "lam" in self.cfg, "consistency: cfg needs 'lam' for training"
        return self.cfg["lam"] * min(1.0, (ei - ON_EPOCH) / RAMP_EPOCHS)

    def due(self, ei, batch_i):
        """batch_i: number of regular steps done in this epoch."""
        # lam_eff > 0: no step at lam 0 (epoch ON_EPOCH) -- an AdamW step with zero gradients still applies
        # momentum and weight decay
        return batch_i % EVERY == 0 and self.lam_eff(ei) > 0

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
        """inserts: (n, WIN) gene-orientation codes -> dm (n, WIN, 4) float32 numpy, 0 at the reference base.
        Full-window ISM; used by the V2 evaluation metric (10_v2_sign_agreement.py), not by training (which uses
        teacher_snv: reference + sampled SNVs only)."""
        n = len(inserts)
        var = np.repeat(inserts[:, None, :], 1 + WIN * 4, axis=1)  # (n, 1 + WIN*4, WIN); slot 0 = reference
        pos = np.repeat(np.arange(WIN), 4)
        base = np.tile(np.arange(4), WIN)
        var[:, 1 + np.arange(WIN * 4), pos] = base[None, :]
        codes = mpra_template(var.reshape(-1, WIN))
        x = onehot(codes, self.device)
        m = self.model
        with torch.autocast(device_type=self.device.type, enabled=False):
            y = m(x, di=NORM_GROUP_MPRA, task="mpra").mpra.reshape(-1)
            y_rc = m(x.flip([1, 2]), di=NORM_GROUP_MPRA, task="mpra").mpra.reshape(-1)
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
            y = m(x, di=NORM_GROUP_MPRA, task="mpra").mpra.reshape(-1)
            y_rc = m(x.flip([1, 2]), di=NORM_GROUP_MPRA, task="mpra").mpra.reshape(-1)
        y = (0.5 * (y + y_rc)).float().cpu().numpy()
        return np.concatenate([y[i0 + 1 : i0 + 1 + len(p)] - y[i0] for i0, (p, _) in zip(ref_i, sel)]).astype(np.float32)

    def sample_uniform(self, rng, inserts_w):
        """One window: snvs distinct uniform positions, 1 random alt base each."""
        k = min(self.cfg["snvs"], WIN)
        pos = rng.choice(WIN, k, replace=False)
        alt = np.array([rng.choice([b for b in range(4) if b != inserts_w[i]]) for i in pos])
        return pos, alt

    def draw_windows(self, rng, n):
        genes = rng.choice(self.train_idx, n, replace=False)
        starts = np.array([rng.integers(0, int(self.data["win_len"][g]) - WIN + 1) for g in genes])
        inserts = np.stack([self.gene_window(g)[s : s + WIN] for g, s in zip(genes, starts)])
        return genes, starts, inserts

    # ---- student -------------------------------------------------------------------------------------------------
    def student_forward(self, x):
        """Genomic path with the conv tower (blocks 0..attach) under no_grad -> T0 coverage (B, T0, bins)."""
        m = self.model
        conv_reprs = []
        for bi, block in enumerate(m.trunk):
            flags = blocks.name_flag[m.trunk_def[bi]["name"]]
            with torch.set_grad_enabled(bi > self.attach):
                if blocks.SPECIES_ARG_FLAG in flags and blocks.CONV_RET_FLAG in flags:
                    x, crs = block(x, NORM_GROUP_GENOMIC)
                    conv_reprs += crs
                elif blocks.SPECIES_ARG_FLAG in flags:
                    x = block(x, NORM_GROUP_GENOMIC)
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
        """Reference + variants per window, genomic strand, random strand (unless force_rc). Returns codes, rc
        flags, exon, index. No input shift (always off since the first consistency_loss_2 run)."""
        d = self.data
        codes, rcs, exon, owner = [], [], [], []
        for w, (gi, s0, (pos, alt, _)) in enumerate(zip(genes, starts, sel)):
            rc = force_rc if force_rc is not None else bool(rng.integers(0, 2))
            ref = d["seq"][gi][1 : 1 + 16384].astype(np.int64)
            L, o, plus = int(d["win_len"][gi]), int(d["win_off"][gi]), d["strand"][gi] > 0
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
        cov = self.student_forward(x).float()
        cov = torch.where(rc_t[:, None, None], cov.flip(-1), cov)  # T0 tracks are unstranded (strand pair = self)
        g = self.readout(cov, self.exon[torch.as_tensor(exon_gi, device=self.device)])
        dg, i0 = [], 0
        for w in range(len(genes)):
            n = int((owner == w).sum())
            dg.append(g[i0 + 1 : i0 + n] - g[i0])
            i0 += n
        return torch.cat(dg)

    # ---- one step ------------------------------------------------------------------------------------------------
    def compute_backward(self, rng, lam):
        """Sampled teacher, per-window Pearson r, backward one window at a time (peak student memory = 1 window of
        1 + snvs inputs). Exact: the per-window terms are additive, so the gradient of mean_w (1 - r_w) is
        accumulated per window and divided by WINDOWS at the end. Returns loss_raw (float, unscaled by lam), dm, dg."""
        genes, starts, inserts = self.draw_windows(rng, WINDOWS)
        pa = [self.sample_uniform(rng, inserts[w]) for w in range(WINDOWS)]
        dm = self.teacher_snv(inserts, pa)
        sel, i0 = [], 0
        for p, a in pa:
            sel.append((p, a, dm[i0 : i0 + len(p)]))
            i0 += len(p)
        loss_sum, dgs = 0.0, []
        for w in range(WINDOWS):
            dg_w = self.student_dg(rng, genes[w : w + 1], starts[w : w + 1], sel[w : w + 1])
            x = torch.as_tensor(sel[w][2], device=self.device)
            x, y = x - x.mean(), dg_w - dg_w.mean()
            r = (x * y).sum() / (x.norm() * y.norm() + 1e-12)
            (lam * (1.0 - r)).backward()
            loss_sum += 1.0 - float(r)
            dgs.append(dg_w.detach())
        for q in self.student_params:
            if q.grad is not None:
                q.grad.div_(WINDOWS)
        return loss_sum / WINDOWS, dm, torch.cat(dgs)

    def step(self, ei, batch_i, optimizer, clipnorm):
        t0 = time.time()
        lam = self.lam_eff(ei)
        was_training = self.model.training
        self.model.eval()
        optimizer.zero_grad(set_to_none=True)
        loss_raw, dm, dg = self.compute_backward(self.rng, lam)
        loss = lam * loss_raw
        bad = [p for p in self.other_params if p.grad is not None]
        assert not bad, f"consistency step: {len(bad)} non-student parameters got gradients"
        gnorm = torch.nn.utils.clip_grad_norm_(self.student_params, max_norm=clipnorm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        self.model.train(was_training)
        dgn = dg.detach().float().cpu().numpy()
        w = np.abs(dm)  # |dm|-weighted sign agreement
        agree = float((w * (np.sign(dgn) == np.sign(dm))).sum() / max(w.sum(), 1e-12))
        self.rows.append(
            dict(epoch=ei, batch=batch_i, lam=lam, loss_raw=float(loss_raw), loss=float(loss), wagree=agree,
                 grad_norm=float(gnorm), dg_sd=float(dgn.std()), dg_absmean=float(np.abs(dgn).mean()),
                 seconds=time.time() - t0)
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
