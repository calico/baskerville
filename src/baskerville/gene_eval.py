#!/usr/bin/env python
# Copyright 2021 Calico Life Sciences LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyranges as pr
from qnorm import quantile_normalize
from scipy.stats import pearsonr
from sklearn.metrics import explained_variance_score

from baskerville import dataset
from baskerville.gene import Transcriptome


def _gene_intervals(regions, bed_path):
    """Write BED6 intervals excluding same-strand overlaps with other genes."""
    excluded = {
        (hit[3], hit.start, hit.end)
        for hit in regions.intersect(regions, s=True, wo=True)
        if hit[3] != hit[9]
    }
    with bed_path.open("w") as bed:
        for region in regions:
            if (region.name, region.start, region.end) not in excluded:
                bed.write(str(region))
    if not bed_path.stat().st_size:
        raise ValueError(f"No eligible intervals for {bed_path.name}")
    return pr.read_bed(str(bed_path))


class GeneCoverage:
    """Reduce coverage on GTF intervals as sequences arrive in dataset order."""

    def __init__(self, data, model, targets, args):
        self.out_dir = Path(args.out_dir)
        self.pseudo_qtl = args.pseudo_qtl
        self.untransform = model.untransform_fn
        gene_tracks = dataset.gene_targets(targets)
        if gene_tracks.empty:
            raise ValueError("No coverage tracks selected for gene evaluation")
        rep, pair = dataset.strand_collapse(gene_tracks)
        positions = targets.index.get_indexer(gene_tracks.index)
        self.metadata = gene_tracks.iloc[rep].copy()
        self.metadata["group"] = dataset.target_groups(self.metadata)
        assay = self.metadata.description.str.split(":").str[0]
        if "assay" in self.metadata:
            assay = self.metadata.assay.fillna(assay)
        self.metadata["assay"] = assay.str.upper()
        self.cage = self.metadata.assay.eq("CAGE").to_numpy()
        self.sum_tracks = self.metadata.assay.isin(["RNA3", "CAGE"]).to_numpy()
        self.tracks = {}

        seqs = pd.read_csv(
            Path(data.data_dir) / "sequences.bed",
            sep="\t",
            names=["Chromosome", "Start", "End", "split"],
            dtype={"Chromosome": str},
        )
        # Rows in dataset order, shard by shard. Numbered shards (train2.zarr,
        # train3.zarr) share one BED label, whose rows are stored in shard order.
        labels = set(seqs.split)
        shards = [Path(path).stem for path in data.zarr_files]
        shards = [s if s in labels else s.rstrip("0123456789") for s in shards]
        seqs = pd.concat([seqs[seqs.split == s] for s in dict.fromkeys(shards)])
        seqs = seqs.reset_index(drop=True)
        if len(seqs) != len(data):
            raise ValueError(
                "Split BED row count differs from the number of dataset examples"
            )
        self.length = data.target_length
        width = data.pool_width
        crop = (data.extra_crop_bp or 0) + model.output_crop_bp() - data.data_crop_bp
        seqs.Start += crop
        seqs.End -= crop
        if (
            crop != (data.extra_crop_bins or 0) * width
            or not (seqs.End - seqs.Start == self.length * width).all()
            or model.model.output_stride != width
        ):
            raise ValueError(
                "Model, cropped target bins and split BED coordinates must align"
            )
        seqs["Row"] = seqs.index
        tx = Transcriptome(args.genes_gtf)
        selected = seqs.iloc[:: args.seq_step]
        # Weight each bin by the mean 1/k over its selected bases, k = windows covering
        # the base, so each base counts once across overlapping windows.
        cover = {
            chrom: (np.sort(w.Start.to_numpy()), np.sort(w.End.to_numpy()))
            for chrom, w in selected.groupby("Chromosome")
        }
        self.overlaps = defaultdict(lambda: defaultdict(list))
        sizes = defaultdict(int)
        for is_cage in np.unique(self.cage):
            cols = np.flatnonzero(self.cage == is_cage)
            for strand, indices in (("+", rep[cols]), ("-", pair[cols])):
                self.tracks[strand, is_cage] = (
                    cols,
                    positions[indices, None],
                    gene_tracks.iloc[indices],
                )

            if is_cage:
                if not any(g.tss for g in tx.genes.values()):
                    raise ValueError(
                        "CAGE requires GTF transcript records or exons with transcript_id"
                    )
                regions = tx.bedtool_tss(flank=width)
                path = self.out_dir / "tss.bed"
            else:
                regions = tx.bedtool_span() if args.span else tx.bedtool_exon()
                path = self.out_dir / "genes.bed"
            genes = _gene_intervals(regions, path)
            hits = pr.PyRanges(selected).join(genes, apply_strand_suffix=False).df
            if hits.empty:
                continue
            for (row, gene, strand), hit in hits.groupby(
                ["Row", "Name", "Strand"], observed=True
            ):
                window = hit.iloc[0]
                bases = np.unique(
                    np.concatenate(
                        [
                            np.arange(max(start, window.Start), min(end, window.End))
                            for start, end in zip(hit.Start_b, hit.End_b)
                        ]
                    )
                )
                starts, ends = cover[window.Chromosome]
                k = np.searchsorted(starts, bases, "right")
                k -= np.searchsorted(ends, bases, "right")
                bins, index, n = np.unique(
                    (bases - window.Start) // width,
                    return_inverse=True,
                    return_counts=True,
                )
                weights = np.bincount(index, 1 / k) / n
                self.overlaps[row][strand, is_cage].append((gene, bins, weights))
                sizes[gene] += len(bins)
        if not sizes:
            raise ValueError("No GTF intervals overlap the selected evaluation windows")
        self.ids = sorted(sizes)
        self.index = {gene: i for i, gene in enumerate(self.ids)}
        self.sizes = np.array([sizes[gene] for gene in self.ids])

        # Weighted centered moments of (preds, targets, log2 preds, log2 targets).
        shape = (len(self.ids), len(self.metadata))
        self.counts = np.zeros(len(self.ids), dtype=int)
        self.weights = np.zeros((len(self.ids), 2))  # exon/span and TSS
        self.means = np.zeros((4, *shape))
        self.squares = np.zeros((4, *shape))
        self.cross = np.zeros(shape)

    def update(self, row, preds, targets):
        """Consume full-resolution (batch, tracks, bins) tensors before subsampling."""
        if preds.shape != targets.shape or preds.shape[-1] != self.length:
            raise ValueError(
                "Coverage predictions and targets must match the expected bin grid"
            )
        for i in range(len(preds)):
            for (strand, is_cage), parts in self.overlaps.get(row + i, {}).items():
                # Transfer and untransform each participating track/bin once.
                bins = np.unique(np.concatenate([p[1] for p in parts]))
                cols, tracks, transforms = self.tracks[strand, is_cage]

                def select(values):
                    selected = values[i, tracks, bins].float().cpu().numpy()
                    return self.untransform(selected, transforms)

                p, y = select(preds), select(targets)
                for gene, gene_bins, weights in parts:
                    j = np.searchsorted(bins, gene_bins)
                    self._add(gene, int(is_cage), cols, p[:, j], y[:, j], weights)

    def _add(self, gene, region, cols, preds, targets, weights):
        g = self.index[gene]
        total = weights.sum()
        previous = self.weights[g, region]
        combined = previous + total
        # Merge weighted block moments into the running ones (Chan et al.).
        values = np.stack((preds, targets, np.log2(preds + 1), np.log2(targets + 1)))
        means = values @ weights / total
        centered = values - means[..., None]
        delta = means - self.means[:, g, cols]
        shrink = previous * total / combined
        self.squares[:, g, cols] += centered**2 @ weights + delta**2 * shrink
        self.cross[g, cols] += (
            centered[2] * centered[3] @ weights + delta[2] * delta[3] * shrink
        )
        self.means[:, g, cols] += delta * (total / combined)
        self.weights[g, region] = combined
        self.counts[g] += len(weights)

    def summaries(self):
        """Gene expression, within-gene log Pearson R and target variance."""
        n = self.weights[:, self.cage.astype(int)]
        n[n == 0] = np.nan
        variance = self.squares[1] / n
        denom = np.sqrt(self.squares[2] * self.squares[3])
        valid = (self.squares[0] / n > 1e-6) & (variance > 1e-6) & (denom > 0)
        within = np.full_like(denom, np.nan)
        np.divide(self.cross, denom, out=within, where=valid)
        # RNA measures density. End tags count once per observed bin.
        n[(n > 0) & ~self.sum_tracks] = 1
        return self.means[0] * n, self.means[1] * n, within, variance

    def finish(self):
        if not np.array_equal(self.counts, self.sizes):
            raise ValueError("Missing coverage for planned GTF intervals")
        _write_reports(
            self.out_dir, self.pseudo_qtl, self.metadata, self.ids, *self.summaries()
        )


def _accuracy(targets, preds):
    """Pearson correlation and explained variance per column."""
    if len(targets) < 2:
        r = np.full(targets.shape[1], np.nan)
    else:
        r = pearsonr(targets, preds, axis=0).statistic
    return r, explained_variance_score(targets, preds, multioutput="raw_values")


def _write_reports(
    out_dir, pseudo_qtl, metadata, gene_ids, preds, targets, within, variance
):
    if pseudo_qtl is not None:
        for ti in range(len(metadata)):
            nonzero = targets[:, ti] > 0
            if nonzero.any():
                for matrix in (preds, targets):
                    matrix[:, ti] += np.quantile(matrix[nonzero, ti], pseudo_qtl)
    for matrix in (preds, targets):
        np.log2(matrix + 1, out=matrix)

    tasks = metadata[["identifier", "group"]].copy()
    genes = pd.DataFrame({"gene_id": gene_ids})
    norm_preds = np.full_like(preds, np.nan)
    norm_targets = np.full_like(targets, np.nan)
    # Exons and promoters need not be covered for the same genes.
    tasks[["pearsonr", "r2", "pearsonr_norm", "r2_norm", "pearsonr_gene"]] = np.nan
    cage = metadata.assay.eq("CAGE").to_numpy()
    for mask in (cage, ~cage):
        if not mask.any():
            continue
        rows = ~np.isnan(variance[:, mask]).any(axis=1)
        if not rows.any():
            continue
        ix = np.ix_(rows, mask)
        tasks.loc[mask, "pearsonr"], tasks.loc[mask, "r2"] = _accuracy(
            targets[ix], preds[ix]
        )
        v = variance[ix]
        keep = v > np.percentile(v, 80, axis=0)
        correlations = pd.DataFrame(np.where(keep, within[ix], np.nan))
        tasks.loc[mask, "pearsonr_gene"] = correlations.mean().to_numpy()

    for group in sorted(metadata.group.unique()):
        mask = (metadata.group == group).to_numpy()
        rows = ~np.isnan(variance[:, mask]).any(axis=1)
        columns = [f"{group}_r", f"{group}_r2", f"{group}_sd"]
        genes[columns] = np.nan
        if not rows.any():
            continue
        ix = np.ix_(rows, mask)
        y, p = quantile_normalize(targets[ix]), quantile_normalize(preds[ix])
        norm_targets[ix], norm_preds[ix] = y, p

        sd = y.std(axis=1)
        valid = (sd >= 1e-5) & (p.std(axis=1) >= 1e-5)
        r, r2 = np.zeros(len(y)), np.zeros(len(y))
        if valid.any():
            r[valid], r2[valid] = _accuracy(y[valid].T, p[valid].T)
        genes.loc[rows, columns] = np.column_stack((r, r2, sd))
        print(f"{group} R: {r.mean():.4f}  R2: {r2.mean():.4f}")
        high_sd = sd > np.median(sd)
        if high_sd.any():
            print(
                f"{group} R (sd50): {r[high_sd].mean():.4f}  R2 (sd50): {r2[high_sd].mean():.4f}"
            )

        y -= y.mean(axis=1, keepdims=True)
        p -= p.mean(axis=1, keepdims=True)
        tasks.loc[mask, "pearsonr_norm"], tasks.loc[mask, "r2_norm"] = _accuracy(y, p)

    tasks["description"] = metadata.description
    for name, values in (
        ("covgene_targets", targets),
        ("covgene_preds", preds),
        ("covgene_targets_norm", norm_targets),
        ("covgene_preds_norm", norm_preds),
        ("covgene_within", within),
        ("covgene_var", variance),
    ):
        pd.DataFrame(values, index=gene_ids, columns=metadata.identifier).to_csv(
            out_dir / f"{name}.tsv.gz", sep="\t", float_format="%.3f"
        )
    tasks.to_csv(out_dir / "acc_covgene.txt", sep="\t")
    print(f"{len(genes)} genes")
    for label, column in (
        ("Overall PearsonR", "pearsonr"),
        ("Overall R2", "r2"),
        ("Normalized PearsonR", "pearsonr_norm"),
        ("Normalized R2", "r2_norm"),
        ("Within-gene PearsonR", "pearsonr_gene"),
    ):
        print(f"{label}: {tasks[column].mean():.4f}")
    # Fold launchers use the final report to recognize completed evaluations.
    pending = out_dir / "covgene_metrics.tsv.tmp"
    genes.to_csv(pending, sep="\t", float_format="%.4f")
    pending.replace(out_dir / "covgene_metrics.tsv")
