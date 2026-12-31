import concurrent
import hashlib
from pathlib import Path
from functools import partial
import json
import os
import sys

import h5py
import numpy as np
import pandas as pd
import pybedtools
import pysam
from tqdm import tqdm
import torch

from baskerville import dataset
from baskerville.dataset import gene_track_mask, gene_targets
from baskerville.delta_hydra import ExactDeltaHydra, validate_delta_hydra_options
from baskerville.gene import (
    Transcriptome,
    find_overlapping_genes,
    interval_output_slice,
)
from baskerville.hardware import configure_float32_precision, warn_if_hydra3_float32
from baskerville import seqnn
from baskerville.vcf import VCF, SNPCluster

MIX_DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def parse_mix_dtype(name: str) -> torch.dtype:
    """Map a --mix_dtype name to a torch dtype, warning on reduced precision."""
    if name != "float32":
        print(
            f"WARNING: --mix_dtype {name} adds rounding noise that can dominate "
            "variant effect scores (small alt - ref differences). Use float32 "
            "unless validated for your model and stats.",
            file=sys.stderr,
        )
    return MIX_DTYPES[name]


def partition_snp_stats(snp_stats):
    """Return cov, covgene, and gene stat lists; bare names default to cov/."""
    cov_stats, covgene_stats, gene_stats = [], [], []
    for stat in snp_stats:
        if stat.startswith("covgene/"):
            covgene_stats.append(stat)
        elif stat.startswith("gene/"):
            gene_stats.append(stat)
        elif stat.startswith("cov/"):
            cov_stats.append(stat)
        else:
            cov_stats.append(f"cov/{stat}")
    return cov_stats, covgene_stats, gene_stats


def write_refalt_targets(targets_df, identifiers, out_dir):
    """Save selected targets and strand partners in a selection-specific run directory."""
    missing = set(identifiers).difference(targets_df["identifier"])
    if missing:
        raise ValueError(f"Unknown track identifiers: {sorted(missing)}")
    selected = targets_df["identifier"].isin(identifiers).to_numpy()
    partners = dataset.strand_pair_indices(targets_df)
    subset = targets_df[selected | selected[partners]].to_csv(sep="\t")

    key = hashlib.sha256(subset.encode()).hexdigest()[:16]
    run_dir = Path(out_dir) / f"snp_refalt_{key}"
    run_dir.mkdir(exist_ok=True)
    path = run_dir / "targets_subset.txt"
    if not path.exists():
        path.write_text(subset)
    return path


def compute_score_quantiles(scores, quantile_thresholds, quantiles):
    """Compute quantile positions for scores.

    Args:
        scores: Array of scores (can be 1D or 2D)
        quantile_thresholds: Array of quantile threshold values for each target
        quantiles: Array of quantile positions (e.g., 0.001, 0.002, ..., 0.999)

    Returns:
        Largest quantile whose threshold each score reaches (0 below all
        thresholds); NaN for NaN scores or targets with NaN thresholds.
    """
    if scores.ndim == 1:
        if quantile_thresholds.shape != quantiles.shape:
            raise ValueError("Expected one threshold per quantile")
        indices = np.searchsorted(quantile_thresholds, scores, side="right")
        ranks = np.concatenate([[0], quantiles])[indices]
        missing = np.isnan(scores) | np.isnan(quantile_thresholds).any()
        return np.where(missing, np.nan, ranks)

    if quantile_thresholds.shape != (scores.shape[1], len(quantiles)):
        raise ValueError("Expected one row of quantile thresholds per target")
    dtype = scores.dtype if np.issubdtype(scores.dtype, np.floating) else float
    result = np.empty(scores.shape, dtype=dtype)
    for i, thresholds in enumerate(quantile_thresholds):
        result[:, i] = compute_score_quantiles(scores[:, i], thresholds, quantiles)
    return result


def configure_scoring_precision(args, gene_stats):
    """Validate scoring options and set precision before model construction."""
    allow_tf32 = getattr(args, "allow_tf32", False)
    if getattr(args, "delta_hydra", False):
        validate_delta_hydra_options(
            mix_dtype=args.mix_dtype,
            allow_tf32=allow_tf32,
            delta_batch_size=getattr(args, "delta_batch_size", 4),
            gene_stats=gene_stats,
        )
        configure_float32_precision(strict_ieee=True)
    elif args.mix_dtype == torch.float32:
        configure_float32_precision(strict_ieee=not allow_tf32)


def _load_snp_model(args, params, targets_df, gene_stats):
    configure_scoring_precision(args, gene_stats)
    seqnn_model = seqnn.SeqNN(params["model"], output_slice=targets_df.index)
    seqnn_model.restore(args.model_file)
    seqnn_model.ensemble_rc = args.rc
    seqnn_model.mix_dtype = args.mix_dtype
    seqnn_model.model.eval()
    seqnn_model.model_di = params.get("train", {}).get("model_di", None)
    warn_if_hydra3_float32(seqnn_model.model, args.mix_dtype)
    if args.compile:
        seqnn_model.compile()

    delta_model = None
    if getattr(args, "delta_hydra", False):
        seqnn_model.mix_dtype = torch.float32  # indel fallback
        delta_model = ExactDeltaHydra(seqnn_model, hi=args.head)
    return seqnn_model, delta_model


def _iter_cluster_variants(
    delta_model,
    seqnn_model,
    sc,
    ref_1hot,
    alt_1hot_list,
    predict,
    args,
    targets_df,
    output_crop,
    output_stride,
    gene_masks,
    gom,
):
    """Yield (ai, snp, snp_seq_bin, rp_cov, ap_cov, rp_gene, ap_gene, score_gom)."""
    if delta_model is None:
        ref_cov_preds, ref_gene_preds = predict(ref_1hot, args.shifts)
        for ai, alt_np in enumerate(alt_1hot_list):
            alt_1hot = torch.tensor(
                np.expand_dims(alt_np, axis=0),
                device=seqnn_model.device,
                dtype=torch.float32,
            )
            snp = sc.snps[ai]
            snp_seq_bin = (snp.pos - sc.start - output_crop) // output_stride
            rp_cov, ap_cov, rp_gene, ap_gene, score_gom = predict_variant(
                predict,
                ref_1hot,
                alt_1hot,
                ref_cov_preds,
                ref_gene_preds,
                snp,
                snp_seq_bin,
                args.shifts,
                args.indel_stitch,
                gene_masks,
                gom,
                output_stride,
            )
            yield ai, snp, snp_seq_bin, rp_cov, ap_cov, rp_gene, ap_gene, score_gom
        return

    win = delta_model.prepare_window(
        seqnn_model,
        ref_1hot,
        head=args.head,
        shifts=args.shifts,
        targets_df=targets_df,
        slice_from_flanks=True,
    )
    ref_cov_preds = win.ref_cov
    ref_cov_stacked = torch.stack(ref_cov_preds)
    batch_size = getattr(args, "delta_batch_size", 4)
    pending = []

    def _flush():
        x_alts = torch.cat([item[2] for item in pending], dim=0)
        rel_bps = [item[3] for item in pending]
        for (ai, snp, _, _), alt_cov in zip(
            pending, win.iter_alt_covs(x_alts, rel_bps=rel_bps)
        ):
            alt_cov_stacked = torch.stack(alt_cov)
            if snp.flipped:
                rp_cov, ap_cov = alt_cov_stacked, ref_cov_stacked
            else:
                rp_cov, ap_cov = ref_cov_stacked, alt_cov_stacked
            snp_seq_bin = (snp.pos - sc.start - output_crop) // output_stride
            yield ai, snp, snp_seq_bin, rp_cov, ap_cov, None, None, gom
        pending.clear()

    for ai, alt_np in enumerate(alt_1hot_list):
        alt_1hot = torch.tensor(
            np.expand_dims(alt_np, axis=0),
            device=seqnn_model.device,
            dtype=torch.float32,
        )
        snp = sc.snps[ai]
        if snp.indel_size() == 0:
            is_snv = len(snp.ref_allele) == 1 and len(snp.alt_allele) == 1
            rel_bp = snp.pos - 1 - sc.start if is_snv else None
            pending.append((ai, snp, alt_1hot, rel_bp))
            if len(pending) == batch_size:
                yield from _flush()
        else:
            if pending:
                yield from _flush()
            snp_seq_bin = (snp.pos - sc.start - output_crop) // output_stride
            with torch.autocast(device_type=seqnn_model.device, enabled=False):
                rp_cov, ap_cov, rp_gene, ap_gene, score_gom = predict_variant(
                    predict,
                    ref_1hot,
                    alt_1hot,
                    ref_cov_preds,
                    [],
                    snp,
                    snp_seq_bin,
                    args.shifts,
                    args.indel_stitch,
                    gene_masks,
                    gom,
                    output_stride,
                )
            yield ai, snp, snp_seq_bin, rp_cov, ap_cov, rp_gene, ap_gene, score_gom

    if pending:
        yield from _flush()


def score_snps(args):
    """Score SNPs in a VCF file with a SeqNN model.

    Variant-centered sequences. Without a GTF, computes gene-agnostic coverage
    stats. With a GTF, also finds overlapping genes and computes gene scores
    (coverage-based + gene head logFC).

    Args:
        args: Arguments from hound_snp.
    """

    #################################################################
    # read parameters and targets

    # read model parameters
    with open(args.params_file) as params_open:
        params = json.load(params_open)
    params_model = params["model"]

    # read targets
    targets_df = pd.read_csv(args.targets_file, sep="\t", index_col=0)

    # gene-level scoring
    score_genes = args.genes_gtf is not None

    cov_stats, covgene_stats, gene_stats = partition_snp_stats(args.snp_stats)

    # covgene/ only: predict gene tracks only
    if score_genes and not cov_stats:
        targets_df = gene_targets(targets_df)

    # per-target local window mask
    if "window" in targets_df.columns:
        local_mask = (targets_df["window"] == "local").values
        if not local_mask.any():
            local_mask = None
    else:
        local_mask = None

    # handle strand pairs
    if "strand_pair" in targets_df.columns:
        # prep strand
        targets_strand_df = dataset.targets_prep_strand(targets_df)

        # set strand pairs (using new indexing)
        params_model["strand_pair"] = dataset.strand_pair_indices(targets_df)

        # construct strand sum transform
        strand_transform = dataset.make_strand_transform(targets_df, targets_strand_df)
    else:
        targets_strand_df = targets_df
        strand_transform = None

    #################################################################
    # setup model

    seqnn_model, delta_model = _load_snp_model(args, params, targets_df, gene_stats)

    # shift outside seqnn
    num_shifts = len(args.shifts)
    output_length = seqnn_model.output_length()
    output_stride = seqnn_model.output_stride()
    output_crop = seqnn_model.output_crop_bp()

    # local window in bins
    window_bins = args.local_window // output_stride if local_mask is not None else None

    # gene head depth
    gene_depth = (
        seqnn_model.output_depth(args.head, head_type="gene") if score_genes else 0
    )
    has_gene_head = gene_depth > 0

    # construct strand masks (gene mode)
    if score_genes and "strand_pair" in targets_df.columns:
        plus_mask = (targets_df.strand != "-").values
        plus_mask = torch.tensor(plus_mask, dtype=torch.bool, device=seqnn_model.device)
        minus_mask = (targets_df.strand != "+").values
        minus_mask = torch.tensor(
            minus_mask, dtype=torch.bool, device=seqnn_model.device
        )
    else:
        plus_mask = minus_mask = None

    # gene-track strand indices for covgene/ slicing (aligned to targets_strand_df)
    if score_genes:
        gene_plus_mask, gene_minus_mask = (
            torch.tensor(idx, dtype=torch.long, device=seqnn_model.device)
            for idx in dataset.gene_strand_indices(targets_df)
        )
        gene_mask_strand = gene_track_mask(targets_strand_df)
        sum_tracks = torch.tensor(
            dataset.gene_sum_tracks(targets_df),
            dtype=torch.bool,
            device=seqnn_model.device,
        )
    else:
        gene_plus_mask = gene_minus_mask = None
        gene_mask_strand = None
        sum_tracks = None

    #################################################################
    # load SNPs

    # clustering SNPs requires a sorted VCF
    snps_clustered = args.cluster_pct > 0

    # filter for worker SNPs
    if hasattr(args, "index_start") and args.index_start is not None:
        start_i = args.index_start
        end_i = args.index_end
    else:
        start_i = None
        end_i = None

    # read SNPs
    vcf_obj = VCF(
        args.vcf_file,
        require_sorted=snps_clustered,
        # flip ALT-matches-reference records for prediction; outputs are swapped back
        flip_ref=True,
        validate_ref_fasta=args.genome_fasta,
        start_i=start_i,
        end_i=end_i,
    )
    snps = vcf_obj.snps

    # cluster SNPs
    if snps_clustered:
        snp_clusters = cluster_snps(snps, params_model["seq_length"], args.cluster_pct)
    else:
        snp_clusters = []
        for snp in snps:
            snp_clusters.append(SNPCluster())
            snp_clusters[-1].add_snp(snp)

    # delimit sequence boundaries
    [sc.delimit(params_model["seq_length"]) for sc in snp_clusters]

    #################################################################
    # load genes (if GTF provided)

    if score_genes:
        transcriptome = Transcriptome(args.genes_gtf)
        gene_trees = transcriptome.gene_trees()

        # convert SNP clusters to GeneSNPClusters with overlapping genes
        gene_cov_t = getattr(args, "gene_cov_t", 0)
        genesnp_clusters = []
        sc_to_gsc = {}
        for ci, sc in enumerate(snp_clusters):
            pstart = sc.start + output_crop
            pend = sc.end - output_crop
            pred_length = pend - pstart
            genes = find_overlapping_genes(gene_trees, sc.chr, pstart, pend)
            # filter by coverage fraction
            if gene_cov_t > 0:
                genes = [
                    g
                    for g in genes
                    if g.coverage_fraction(
                        pstart,
                        pred_length,
                        output_stride,
                        span=getattr(args, "span", False),
                    )
                    >= gene_cov_t
                ]
            if genes:
                gsc = GeneSNPCluster()
                gsc.chr = sc.chr
                gsc.start = sc.start
                gsc.end = sc.end
                gsc.pstart = pstart
                gsc.pend = pend
                for gene in genes:
                    gsc.add_gene(gene)
                for snp in sc.snps:
                    gsc.add_snp(snp)
                genesnp_clusters.append(gsc)
                sc_to_gsc[ci] = gsc

        # without cov/ stats, gene-less clusters produce nothing
        if not cov_stats:
            snp_clusters = genesnp_clusters
            sc_to_gsc = dict(enumerate(genesnp_clusters))

    # open genome FASTA
    genome_open = pysam.Fastafile(args.genome_fasta)

    #################################################################
    # predict SNP scores, write output

    # setup output
    targets_out_df = targets_strand_df.reset_index(drop=True)
    targets_out_df.to_csv(f"{args.out_dir}/targets_cov.txt", sep="\t")

    # validate: gene/ stats require gene head
    if gene_stats and not has_gene_head:
        print(
            f"WARNING: gene/ stats {gene_stats} requested but model has no gene head. Ignoring."
        )
        gene_stats = []

    # write gene targets table
    if gene_stats and getattr(args, "targets_gene_file", None):
        targets_gene_df = pd.read_csv(args.targets_gene_file, sep="\t", index_col=0)
        targets_gene_df.to_csv(f"{args.out_dir}/targets_gene.txt", sep="\t")

    # write covgene targets table (gene-track subset of strand-collapsed targets)
    if covgene_stats and score_genes:
        targets_out_df[gene_mask_strand].to_csv(
            f"{args.out_dir}/targets_covgene.txt", sep="\t"
        )

    # HDF5 keys for pair-indexed stats (already prefixed)
    pair_h5_keys = covgene_stats + gene_stats

    scores_out = initialize_output_h5(
        args.out_dir,
        snps,
        output_length,
        targets_out_df.shape[0],
        num_shifts,
        cov_stats=cov_stats,
        covgene_stats=covgene_stats if score_genes else (),
        gene_stats=gene_stats if score_genes else (),
        genesnp_clusters=genesnp_clusters if score_genes else None,
        gene_depth=gene_depth,
        raw_depth=targets_df.shape[0],
        covgene_depth=int(gene_mask_strand.sum()) if score_genes else None,
    )

    # write to HDF5 in CPU thread
    def hdf5_write_cov(scores, si):
        for cov_stat in cov_stats:
            scores_out[cov_stat][si] = scores[cov_stat]

    def hdf5_write_pair(cov_scores, gene_head_scores, score_index):
        for stat, scores in {**cov_scores, **gene_head_scores}.items():
            scores_out[stat][score_index] = scores

    # futures for cov writes; drained after the loop so a write failure
    # (e.g. a shape mismatch) raises instead of silently leaving zeros
    cov_write_futures = []

    # SNP-gene pair index
    sgi = 0

    # SNP index
    si = 0

    with concurrent.futures.ThreadPoolExecutor() as executor:
        with (
            torch.no_grad(),
            torch.autocast(device_type=seqnn_model.device, dtype=args.mix_dtype),
        ):
            # initialize 1 hot encoding
            if snp_clusters:
                sc0 = snp_clusters[0]
                s1l = executor.submit(
                    sc0.get_1hots, genome_open, seq_flank(sc0, args.shifts)
                )

            for ci, sc in enumerate(
                tqdm(snp_clusters, unit=" cluster", desc="SNP clusters")
            ):
                # pull latest 1 hot encoding
                snp_1hot_list = s1l.result()
                ref_1hot = np.expand_dims(snp_1hot_list[0], axis=0)
                ref_1hot = torch.tensor(
                    ref_1hot, device=seqnn_model.device, dtype=torch.float32
                )

                # submit next 1 hot encoding
                if ci + 1 < len(snp_clusters):
                    sc1 = snp_clusters[ci + 1]
                    s1l = executor.submit(
                        sc1.get_1hots, genome_open, seq_flank(sc1, args.shifts)
                    )

                # build gene masks if this cluster has genes
                gsc = sc_to_gsc.get(ci) if score_genes else None
                if gsc is not None and (covgene_stats or gene_stats):
                    gene_masks = partial(
                        frame_gene_masks,
                        gsc,
                        output_stride,
                        output_length,
                        seqnn_model.device,
                        getattr(args, "span", False),
                    )
                    gom, _ = gene_masks()
                else:
                    gene_masks = gom = None

                # predict, passing gene masks to the model when a gene head exists
                def predict(x_1hot, shifts, indel_size=0, var_pos=0):
                    masks = None
                    if has_gene_head and gene_masks is not None:
                        masks = lambda shift: gene_masks(shift, indel_size, var_pos)
                    return predict_allele(
                        seqnn_model, x_1hot, shifts, args.head, targets_df, masks
                    )

                for (
                    ai,
                    snp,
                    snp_seq_bin,
                    rp_cov,
                    ap_cov,
                    rp_gene,
                    ap_gene,
                    score_gom,
                ) in _iter_cluster_variants(
                    delta_model,
                    seqnn_model,
                    sc,
                    ref_1hot,
                    snp_1hot_list[1:],
                    predict,
                    args,
                    targets_df,
                    output_crop,
                    output_stride,
                    gene_masks,
                    gom,
                ):
                    # full-sequence coverage scores (always)
                    if cov_stats:
                        scores = compute_scores_cov(
                            rp_cov,
                            ap_cov,
                            cov_stats,
                            strand_transform,
                            local_mask=local_mask,
                            snp_seq_bin=snp_seq_bin,
                            window_bins=window_bins,
                        )
                        cov_write_futures.append(
                            executor.submit(hdf5_write_cov, scores, si)
                        )

                    # gene-sliced scores (when GTF provided and SNP overlaps genes)
                    if gsc is not None and (covgene_stats or gene_stats):
                        score_indel = (
                            snp.indel_size()
                            if args.indel_stitch and snp.indel_size() < 0
                            else 0
                        )
                        for gi, gene in enumerate(gsc.genes):
                            track_idx = (
                                gene_minus_mask
                                if gene.strand == "-"
                                else gene_plus_mask
                            )
                            cov_scores = score_gene_cov(
                                rp_cov,
                                ap_cov,
                                gene,
                                score_gom[0, gi],
                                gsc.pstart,
                                gsc.pend - gsc.pstart,
                                output_stride,
                                track_idx,
                                covgene_stats,
                                sum_tracks,
                                span=getattr(args, "span", False),
                                indel_size=score_indel,
                                var_pos=snp.pos,
                            )

                            # gene head scores
                            gene_head_scores = {}
                            if gene_stats and rp_gene is not None:
                                gene_head_scores = compute_scores_gene(
                                    rp_gene[:, :, gi],
                                    ap_gene[:, :, gi],
                                    gene_stats,
                                )

                            executor.submit(
                                hdf5_write_pair, cov_scores, gene_head_scores, sgi
                            )

                            sgi += 1

                    del rp_cov, ap_cov
                    si += 1

    # surface any cov-write exceptions (executor swallows them otherwise)
    for f in cov_write_futures:
        f.result()

    # close genome
    genome_open.close()

    # verify gene index count
    if score_genes and (covgene_stats or gene_stats):
        out_snpgene_num = len(scores_out["snp_idx"])
        assert sgi == out_snpgene_num, (
            f"SNP-gene index {sgi} does not match expected {out_snpgene_num}"
        )

    # compute quantiles
    if cov_stats:
        write_quantiles(scores_out, cov_stats, args.norm_file)
    if score_genes and pair_h5_keys:
        write_quantiles(scores_out, pair_h5_keys, args.norm_file)

    # Mark job as completed before closing
    del scores_out["progress_status"]
    scores_out.create_dataset("progress_status", data="completed".encode("utf-8"))
    scores_out.close()


def score_gene_snps(args):
    """Score SNPs with gene-centered sequences.

    Centers sequences on gene clusters. Computes coverage-based gene scores
    and optionally gene head scores (logFC_cov, logFC_gene).

    Args:
        args: Arguments from hound_snp.
    """

    #################################################################
    # read parameters and targets

    # read model parameters
    with open(args.params_file) as params_open:
        params = json.load(params_open)
    params_model = params["model"]

    # read targets; gene-centered mode scores gene tracks only
    targets_df = pd.read_csv(args.targets_file, sep="\t", index_col=0)
    targets_df = gene_targets(targets_df)

    # handle strand pairs
    if "strand_pair" in targets_df.columns:
        # prep strand
        targets_strand_df = dataset.targets_prep_strand(targets_df)

        # set strand pairs (using new indexing)
        params_model["strand_pair"] = dataset.strand_pair_indices(targets_df)
    else:
        targets_strand_df = targets_df

    #################################################################
    # setup model

    # Full-sequence coverage stats are ignored on gene-centered sequences.
    _, covgene_stats, gene_stats = partition_snp_stats(args.snp_stats)

    seqnn_model, delta_model = _load_snp_model(args, params, targets_df, gene_stats)

    # shift outside seqnn
    num_shifts = len(args.shifts)
    output_length = seqnn_model.output_length()
    output_stride = seqnn_model.output_stride()
    output_crop = seqnn_model.output_crop_bp()

    # gene head depth (0 if no gene head)
    gene_depth = seqnn_model.output_depth(args.head, head_type="gene")
    has_gene_head = gene_depth > 0

    # construct aligned strand indices
    plus_mask, minus_mask = (
        torch.tensor(idx, dtype=torch.long, device=seqnn_model.device)
        for idx in dataset.gene_strand_indices(targets_df)
    )
    sum_tracks = torch.tensor(
        dataset.gene_sum_tracks(targets_df),
        dtype=torch.bool,
        device=seqnn_model.device,
    )

    #################################################################
    # load SNPs

    # filter for worker SNPs
    if hasattr(args, "index_start") and args.index_start is not None:
        start_i = args.index_start
        end_i = args.index_end
    else:
        start_i = None
        end_i = None

    # read SNPs
    vcf_obj = VCF(
        args.vcf_file,
        require_sorted=True,
        flip_ref=False,
        validate_ref_fasta=args.genome_fasta,
        start_i=start_i,
        end_i=end_i,
        pregrouped_seqs=args.pregrouped_seqs,
    )
    snps = vcf_obj.snps

    # read genes
    transcriptome = Transcriptome(args.genes_gtf)

    if args.pregrouped_seqs:
        if output_crop != 0:
            raise NotImplementedError(
                "Pregrouped sequences are currently not supported with output cropping."
            )
        genesnp_clusters = construct_pregrouped_geneclusters(transcriptome, snps)

    else:
        # cluster genes
        genesnp_clusters = cluster_genes(
            transcriptome, params_model["seq_length"], args.cluster_pct
        )

        # delimit sequence boundaries
        [
            gsc.delimit(params_model["seq_length"], output_crop)
            for gsc in genesnp_clusters
        ]

        # assign SNPs to genes
        map_snps_genes(snps, genesnp_clusters)

        # remove genes w/o SNPs
        genesnp_clusters = [gsc for gsc in genesnp_clusters if len(gsc.snps) > 0]

    # open genome FASTA
    genome_open = pysam.Fastafile(args.genome_fasta)

    #################################################################
    # predict SNP scores, write output

    # setup output
    targets_out_df = targets_strand_df.reset_index(drop=True)
    targets_out_df.to_csv(f"{args.out_dir}/targets_cov.txt", sep="\t")

    # validate: gene/ stats require gene head
    if gene_stats and not has_gene_head:
        print(
            f"WARNING: gene/ stats {gene_stats} requested but model has no gene head. Ignoring."
        )
        gene_stats = []

    # write gene targets table
    if gene_stats and getattr(args, "targets_gene_file", None):
        targets_gene_df = pd.read_csv(args.targets_gene_file, sep="\t", index_col=0)
        targets_gene_df.to_csv(f"{args.out_dir}/targets_gene.txt", sep="\t")

    # write covgene targets table (all targets are gene tracks here)
    if covgene_stats:
        targets_out_df.to_csv(f"{args.out_dir}/targets_covgene.txt", sep="\t")

    pair_h5_keys = covgene_stats + gene_stats

    scores_out = initialize_output_h5(
        args.out_dir,
        snps,
        output_length,
        targets_out_df.shape[0],
        num_shifts,
        covgene_stats=covgene_stats,
        gene_stats=gene_stats if has_gene_head else (),
        genesnp_clusters=genesnp_clusters,
        gene_depth=gene_depth,
    )

    # write to HDF5 in CPU thread
    def hdf5_write_pair(cov_scores, gene_head_scores, score_index):
        for stat, scores in {**cov_scores, **gene_head_scores}.items():
            scores_out[stat][score_index] = scores

    # SNP-gene pair index
    sgi = 0

    with concurrent.futures.ThreadPoolExecutor() as executor:
        with (
            torch.no_grad(),
            torch.autocast(device_type=seqnn_model.device, dtype=args.mix_dtype),
        ):
            for gsc in tqdm(genesnp_clusters, unit=" cluster", desc="gene clusters"):
                snp_1hot_list = gsc.get_1hots(genome_open, seq_flank(gsc, args.shifts))
                ref_1hot = np.expand_dims(snp_1hot_list[0], axis=0)
                ref_1hot = torch.tensor(
                    ref_1hot, device=seqnn_model.device, dtype=torch.float32
                )

                # build gene masks
                gene_masks = partial(
                    frame_gene_masks,
                    gsc,
                    output_stride,
                    output_length,
                    seqnn_model.device,
                    args.span,
                )
                gom, _ = gene_masks()

                # predict, passing gene masks to the model when a gene head exists
                def predict(x_1hot, shifts, indel_size=0, var_pos=0):
                    masks = None
                    if has_gene_head:
                        masks = lambda shift: gene_masks(shift, indel_size, var_pos)
                    return predict_allele(
                        seqnn_model, x_1hot, shifts, args.head, targets_df, masks
                    )

                for (
                    ai,
                    snp,
                    snp_seq_bin,
                    rp_cov,
                    ap_cov,
                    rp_gene,
                    ap_gene,
                    score_gom,
                ) in _iter_cluster_variants(
                    delta_model,
                    seqnn_model,
                    gsc,
                    ref_1hot,
                    snp_1hot_list[1:],
                    predict,
                    args,
                    targets_df,
                    output_crop,
                    output_stride,
                    gene_masks,
                    gom,
                ):
                    score_indel = (
                        snp.indel_size()
                        if args.indel_stitch and snp.indel_size() < 0
                        else 0
                    )
                    for gi, gene in enumerate(gsc.genes):
                        track_idx = plus_mask if gene.strand == "+" else minus_mask
                        cov_scores = score_gene_cov(
                            rp_cov,
                            ap_cov,
                            gene,
                            score_gom[0, gi],
                            gsc.pstart,
                            gsc.pend - gsc.pstart,
                            output_stride,
                            track_idx,
                            covgene_stats,
                            sum_tracks,
                            span=getattr(args, "span", False),
                            indel_size=score_indel,
                            var_pos=snp.pos,
                        )

                        # gene head scores
                        gene_head_scores = {}
                        if gene_stats and has_gene_head and rp_gene is not None:
                            gene_head_scores = compute_scores_gene(
                                rp_gene[:, :, gi],
                                ap_gene[:, :, gi],
                                gene_stats,
                            )

                        # write
                        executor.submit(
                            hdf5_write_pair, cov_scores, gene_head_scores, sgi
                        )

                        # update SNP-gene index
                        sgi += 1

                    del rp_cov, ap_cov

    # close open files
    genome_open.close()

    out_snpgene_num = len(scores_out["snp_idx"])
    assert sgi == out_snpgene_num, (
        f"SNP-gene index {sgi} does not match expected {out_snpgene_num}"
    )

    # compute quantiles
    write_quantiles(scores_out, pair_h5_keys, args.norm_file)

    # Mark job as completed before closing
    del scores_out["progress_status"]
    scores_out.create_dataset("progress_status", data="completed".encode("utf-8"))
    scores_out.close()


def cluster_genes(transcriptome, seq_length: int, center_pct: float):
    """Cluster genes into regions that will satisfy the required center_pct.

    Args:
        transcriptome (Transcriptome): Transcriptome object.
        seq_length (int): Sequence length.
        center_pct (float): Percent of sequence length to cluster genes.
    """
    valid_gene_distance = int(seq_length * center_pct)

    gene_clusters = []

    # re-sort genes by midpoint
    chromosomes = set([gene.chrom for gene in transcriptome.genes.values()])
    for chrom in chromosomes:
        gene_pos = []
        gene_objs = []
        for gene in transcriptome.genes.values():
            if gene.chrom == chrom:
                gene_pos.append(gene.midpoint())
                gene_objs.append(gene)

        cluster_pos0 = -valid_gene_distance
        for gi in np.argsort(gene_pos):
            gene = gene_objs[gi]
            if gene_pos[gi] < cluster_pos0 + valid_gene_distance:
                # append to latest cluster
                gene_clusters[-1].add_gene(gene)
            else:
                # initialize new cluster
                gene_clusters.append(GeneSNPCluster())
                gene_clusters[-1].add_gene(gene)
                cluster_pos0 = gene_pos[gi]

    return gene_clusters


def construct_pregrouped_geneclusters(transcriptome, snps):
    """Construct pre-grouped gene clusters.

    Args:
        transcriptome (Transcriptome): Transcriptome object.
        snps [SNP]: List of SNPs.

    Returns:
        List[GeneSNPCluster]: List of pre-grouped gene clusters.
    """

    gene_snp_clusters_dict = {}

    for snp in snps:
        for gene_id in snp.linked_gene_ids:
            gene = transcriptome.genes.get(gene_id, None)
            if gene is None:
                raise ValueError(
                    f"SNP {snp.chr}:{snp.pos} references gene_id {gene_id} not found in Transcriptome."
                )

            if (snp.chr, snp.seq_start, snp.seq_end) in gene_snp_clusters_dict:
                # use existing cluster
                gsc = gene_snp_clusters_dict[(snp.chr, snp.seq_start, snp.seq_end)]

                existing_gene_ids = {g.kv["gene_id"] for g in gsc.genes}
                if gene.kv["gene_id"] not in existing_gene_ids:
                    gsc.add_gene(gene)
                if snp not in gsc.snps:
                    gsc.add_snp(snp)
            else:
                # initialize new GeneSNPCluster
                gsc = GeneSNPCluster()
                gsc.chr = snp.chr
                gsc.start = snp.seq_start
                gsc.end = snp.seq_end
                gsc.pstart = gsc.start
                gsc.pend = gsc.end
                gsc.add_gene(gene)
                gsc.add_snp(snp)
                gene_snp_clusters_dict[(gsc.chr, gsc.start, gsc.end)] = gsc

    gene_snp_clusters = list(gene_snp_clusters_dict.values())
    return gene_snp_clusters


def cluster_snps(snps, seq_len: int, center_pct: float):
    """Cluster a sorted list of SNPs into regions that will satisfy
       the required center_pct.

    Args:
        snps [SNP]: List of SNPs.
        seq_len (int): Sequence length.
        center_pct (float): Percent of sequence length to cluster SNPs.
    """
    valid_snp_distance = int(seq_len * center_pct)

    snp_clusters = []
    cluster_chr = None

    for snp in snps:
        if snp.chr == cluster_chr and snp.pos < cluster_pos0 + valid_snp_distance:
            # append to latest cluster
            snp_clusters[-1].add_snp(snp)
        else:
            # initialize new cluster
            snp_clusters.append(SNPCluster())
            snp_clusters[-1].add_snp(snp)
            cluster_chr = snp.chr
            cluster_pos0 = snp.pos

    return snp_clusters


def compute_scores_cov(
    ref_preds,
    alt_preds,
    snp_stats,
    strand_transform=None,
    local_mask=None,
    snp_seq_bin=None,
    window_bins=None,
    exon_bins=None,
    sum_tracks=None,
):
    """Compute SNP scores from reference and alternative predictions.

    Args:
        ref_preds (torch.Tensor): Reference predictions SxTxL.
        alt_preds (torch.Tensor): Alternative predictions SxTxL.
        snp_stats [str]: List of SNP stats to compute.
        strand_transform (scipy.sparse): Strand transform matrix.
        local_mask (np.ndarray): Boolean mask (T,) for targets using local window.
        snp_seq_bin (int): SNP bin position in output space.
        window_bins (int): Local window size in bins.
    """

    # strip any cov/ or covgene/ prefix for internal logic; remap at return
    bare_to_orig = {s.split("/")[-1]: s for s in snp_stats}
    bare_stats = list(bare_to_orig)

    # initialize scores dict (keyed by bare names internally)
    scores = {}
    num_shifts = ref_preds.shape[0]
    seq_len = ref_preds.shape[2]

    # precompute windowed slices for local targets
    if local_mask is not None and local_mask.any():
        lm = torch.tensor(local_mask, device=ref_preds.device)
        ws = max(0, snp_seq_bin - window_bins // 2)
        we = min(seq_len, snp_seq_bin + window_bins // 2)
        ref_win = ref_preds[:, lm, ws:we]
        alt_win = alt_preds[:, lm, ws:we]
    else:
        lm = None

    # handle CPU conversion, strand transform, and clipping
    def strand_clip_save(key, score, d2=False):
        score = score.cpu().numpy().T
        if strand_transform is not None:
            if d2:
                score = np.power(score, 2)
                score = score @ strand_transform
                score = np.sqrt(score)
            else:
                score = score @ strand_transform
        score = np.clip(score, np.finfo(np.float16).min, np.finfo(np.float16).max)
        scores[key] = score.astype("float16")

    # pre-compute sum statistics
    ref_preds_sum = ref_preds.sum(dim=(0, 2)) / num_shifts
    alt_preds_sum = alt_preds.sum(dim=(0, 2)) / num_shifts
    if lm is not None:
        ref_preds_sum[lm] = ref_win.sum(dim=(0, 2)) / num_shifts
        alt_preds_sum[lm] = alt_win.sum(dim=(0, 2)) / num_shifts

    # compare reference to alternative via sum subtraction
    if "SUM" in bare_stats:
        score_sum = alt_preds_sum - ref_preds_sum
        strand_clip_save("SUM", score_sum)
        del score_sum

    if "logSUM" in bare_stats:
        ref_preds_log_sum = torch.log2(ref_preds + 1).sum(dim=(0, 2)) / num_shifts
        alt_preds_log_sum = torch.log2(alt_preds + 1).sum(dim=(0, 2)) / num_shifts
        if lm is not None:
            ref_preds_log_sum[lm] = torch.log2(ref_win + 1).sum(dim=(0, 2)) / num_shifts
            alt_preds_log_sum[lm] = torch.log2(alt_win + 1).sum(dim=(0, 2)) / num_shifts
        score_sum = alt_preds_log_sum - ref_preds_log_sum
        strand_clip_save("logSUM", score_sum)
        del score_sum, ref_preds_log_sum, alt_preds_log_sum

    # log fold change of summed predictions (logFC and logSED are synonymous)
    if "logFC" in bare_stats or "logSED" in bare_stats:
        ref_expr, alt_expr = ref_preds_sum, alt_preds_sum
        if exon_bins is not None:
            if sum_tracks is None:
                scale = 1.0 / exon_bins
            else:
                mask = torch.as_tensor(
                    sum_tracks, dtype=torch.bool, device=ref_expr.device
                )
                scale = torch.where(mask, 1.0, 1.0 / exon_bins).to(ref_expr.dtype)
            ref_expr = ref_expr * scale
            alt_expr = alt_expr * scale
        ref_sum_log = torch.log2(ref_expr + 1)
        alt_sum_log = torch.log2(alt_expr + 1)
        score_logfc = alt_sum_log - ref_sum_log
        if "logFC" in bare_stats:
            strand_clip_save("logFC", score_logfc)
        if "logSED" in bare_stats:
            strand_clip_save("logSED", score_logfc)
        del ref_sum_log, alt_sum_log, score_logfc

    # L1 norm of difference vector
    if "D1" in bare_stats:
        altref_diff = alt_preds - ref_preds
        score_d1 = torch.linalg.vector_norm(altref_diff, ord=1, dim=2).mean(dim=0)
        if lm is not None:
            win_diff = alt_win - ref_win
            score_d1[lm] = torch.linalg.vector_norm(win_diff, ord=1, dim=2).mean(dim=0)
        strand_clip_save("D1", score_d1)
        del altref_diff, score_d1

    if "logD1" in bare_stats:
        altref_log_diff = torch.log2(alt_preds + 1) - torch.log2(ref_preds + 1)
        score_d1 = torch.linalg.vector_norm(altref_log_diff, ord=1, dim=2).mean(dim=0)
        if lm is not None:
            win_log_diff = torch.log2(alt_win + 1) - torch.log2(ref_win + 1)
            score_d1[lm] = torch.linalg.vector_norm(win_log_diff, ord=1, dim=2).mean(
                dim=0
            )
        strand_clip_save("logD1", score_d1)
        del altref_log_diff, score_d1

    # L2 norm of difference vector
    if "D2" in bare_stats:
        altref_diff = alt_preds - ref_preds
        score_d2 = torch.linalg.vector_norm(altref_diff, ord=2, dim=2).mean(dim=0)
        if lm is not None:
            win_diff = alt_win - ref_win
            score_d2[lm] = torch.linalg.vector_norm(win_diff, ord=2, dim=2).mean(dim=0)
        strand_clip_save("D2", score_d2, d2=True)
        del altref_diff, score_d2

    if "logD2" in bare_stats:
        altref_log_diff = torch.log2(alt_preds + 1) - torch.log2(ref_preds + 1)
        score_d2 = torch.linalg.vector_norm(altref_log_diff, ord=2, dim=2).mean(dim=0)
        if lm is not None:
            win_log_diff = torch.log2(alt_win + 1) - torch.log2(ref_win + 1)
            score_d2[lm] = torch.linalg.vector_norm(win_log_diff, ord=2, dim=2).mean(
                dim=0
            )
        strand_clip_save("logD2", score_d2, d2=True)
        del altref_log_diff, score_d2

    # normalized distribution scores (for splicing QTL detection)
    nD_stats = {"nD1", "nD2", "nDinf", "JSD", "lnD1", "lnD2", "lnDinf", "lJSD"}
    if nD_stats & set(bare_stats):
        eps = 1e-8

        def normalize_to_dist(preds, do_log=False):
            if do_log:
                preds = torch.log2(preds + 1)
            return preds / (preds.sum(dim=2, keepdim=True) + eps)

        for do_log, prefix in [(False, ""), (True, "l")]:
            active = [
                s
                for s in [
                    f"{prefix}nD1",
                    f"{prefix}nD2",
                    f"{prefix}nDinf",
                    f"{prefix}JSD",
                ]
                if s in bare_stats
            ]
            if not active:
                continue

            ref_norm = normalize_to_dist(ref_preds, do_log=do_log)
            alt_norm = normalize_to_dist(alt_preds, do_log=do_log)
            if lm is not None:
                ref_win_norm = normalize_to_dist(ref_win, do_log=do_log)
                alt_win_norm = normalize_to_dist(alt_win, do_log=do_log)

            norm_diff = alt_norm - ref_norm
            if lm is not None:
                win_norm_diff = alt_win_norm - ref_win_norm

            if f"{prefix}nD1" in bare_stats:
                score = torch.linalg.vector_norm(norm_diff, ord=1, dim=2).mean(dim=0)
                if lm is not None:
                    score[lm] = torch.linalg.vector_norm(
                        win_norm_diff, ord=1, dim=2
                    ).mean(dim=0)
                strand_clip_save(f"{prefix}nD1", score)
                del score

            if f"{prefix}nD2" in bare_stats:
                score = torch.linalg.vector_norm(norm_diff, ord=2, dim=2).mean(dim=0)
                if lm is not None:
                    score[lm] = torch.linalg.vector_norm(
                        win_norm_diff, ord=2, dim=2
                    ).mean(dim=0)
                strand_clip_save(f"{prefix}nD2", score, d2=True)
                del score

            if f"{prefix}nDinf" in bare_stats:
                score = torch.linalg.vector_norm(
                    norm_diff, ord=float("inf"), dim=2
                ).mean(dim=0)
                if lm is not None:
                    score[lm] = torch.linalg.vector_norm(
                        win_norm_diff, ord=float("inf"), dim=2
                    ).mean(dim=0)
                strand_clip_save(f"{prefix}nDinf", score)
                del score

            if f"{prefix}JSD" in bare_stats:
                m = 0.5 * (ref_norm + alt_norm)
                jsd = 0.5 * torch.xlogy(ref_norm, ref_norm / (m + eps)).sum(dim=2)
                jsd += 0.5 * torch.xlogy(alt_norm, alt_norm / (m + eps)).sum(dim=2)
                score = jsd.mean(dim=0)
                if lm is not None:
                    m_win = 0.5 * (ref_win_norm + alt_win_norm)
                    jsd_win = 0.5 * torch.xlogy(
                        ref_win_norm, ref_win_norm / (m_win + eps)
                    ).sum(dim=2)
                    jsd_win += 0.5 * torch.xlogy(
                        alt_win_norm, alt_win_norm / (m_win + eps)
                    ).sum(dim=2)
                    score[lm] = jsd_win.mean(dim=0)
                    del m_win, jsd_win
                strand_clip_save(f"{prefix}JSD", score)
                del score

            del ref_norm, alt_norm, norm_diff
            if lm is not None:
                del ref_win_norm, alt_win_norm, win_norm_diff

    # predictions
    if "REF" in bare_stats:
        ref_preds_cpu = ref_preds.cpu().numpy().transpose(0, 2, 1)
        ref_preds_cpu = np.clip(
            ref_preds_cpu, np.finfo(np.float16).min, np.finfo(np.float16).max
        )
        scores["REF"] = ref_preds_cpu.astype("float16")
        del ref_preds_cpu
    if "ALT" in bare_stats:
        alt_preds_cpu = alt_preds.cpu().numpy().transpose(0, 2, 1)
        alt_preds_cpu = np.clip(
            alt_preds_cpu, np.finfo(np.float16).min, np.finfo(np.float16).max
        )
        scores["ALT"] = alt_preds_cpu.astype("float16")
        del alt_preds_cpu

    return {bare_to_orig[k]: v for k, v in scores.items()}


def compute_scores_gene(ref_preds, alt_preds, gene_stats):
    """Compute gene head scores from reference and alternative predictions.

    Args:
        ref_preds (torch.Tensor): Reference gene predictions (S, T_gene).
        alt_preds (torch.Tensor): Alternative gene predictions (S, T_gene).
        gene_stats [str]: List of gene head stats to compute (may include gene/ prefix).

    Returns:
        dict: Mapping original stat name to float16 numpy array.
    """
    bare_to_orig = {s.split("/")[-1]: s for s in gene_stats}
    bare_stats = list(bare_to_orig)
    scores = {}
    if "logFC" in bare_stats:
        ref_mean = ref_preds.mean(dim=0)
        alt_mean = alt_preds.mean(dim=0)
        logfc = torch.log2(alt_mean + 1) - torch.log2(ref_mean + 1)
        logfc = logfc.cpu().numpy()
        logfc = np.clip(logfc, np.finfo(np.float16).min, np.finfo(np.float16).max)
        scores["logFC"] = logfc.astype("float16")
    return {bare_to_orig[k]: v for k, v in scores.items()}


def initialize_output_h5(
    out_dir,
    snps,
    output_length,
    output_depth,
    num_shifts,
    cov_stats=(),
    covgene_stats=(),
    gene_stats=(),
    genesnp_clusters=None,
    gene_depth=0,
    raw_depth=None,
    covgene_depth=None,
):
    """Initialize an output HDF5 file for SNP scoring.

    Args:
        out_dir (str): Output directory.
        snps [SNP]: List of SNPs.
        output_length (int): Targets' sequence length.
        output_depth (int): Number of coverage targets.
        num_shifts (int): Number of shifts.
        cov_stats (list[str]): Coverage stats, prefixed with cov/ (e.g. cov/logD2).
        covgene_stats (list[str]): Gene-sliced coverage stats, prefixed with covgene/.
        gene_stats (list[str]): Gene head stats, prefixed with gene/.
        genesnp_clusters [GeneSNPCluster]: Gene sequence clusters (only for gene mode).
        gene_depth (int): Number of gene head targets (0 if no gene head).
        raw_depth (int): Target count BEFORE strand collapse, used for the
            cov/REF and cov/ALT datasets (raw per-target predictions are not
            strand-summed). Defaults to output_depth when None.
        covgene_depth (int): Target count for covgene/ datasets (gene-track
            subset of strand-collapsed targets). Defaults to output_depth.
    """
    num_snps = len(snps)

    scores_out = h5py.File(f"{out_dir}/scores.h5", "w")

    # Write progress status as initialized
    scores_out.create_dataset("progress_status", data="initialized".encode("utf-8"))

    # write SNPs
    snp_ids_np = np.array([snp.rsid for snp in snps], "S")
    scores_out.create_dataset("snp", data=snp_ids_np)

    # write SNP chr
    snp_chr = np.array([snp.chr for snp in snps], "S")
    scores_out.create_dataset("chr", data=snp_chr)

    # write SNP pos
    snp_pos = np.array([snp.pos for snp in snps], dtype="uint32")
    scores_out.create_dataset("pos", data=snp_pos)

    # write SNP reference allele
    snp_refs = []
    snp_alts = []
    for snp in snps:
        if snp.flipped:
            snp_refs.append(snp.alt_allele)
            snp_alts.append(snp.ref_allele)
        else:
            snp_refs.append(snp.ref_allele)
            snp_alts.append(snp.alt_allele)
    scores_out.create_dataset("ref_allele", data=np.array(snp_refs, "S"))
    scores_out.create_dataset("alt_allele", data=np.array(snp_alts, "S"))

    # SNP-indexed coverage stats (cov/)
    for cov_stat in cov_stats:
        if cov_stat in ["cov/REF", "cov/ALT"]:
            scores_out.create_dataset(
                cov_stat,
                shape=(
                    num_snps,
                    num_shifts,
                    output_length,
                    output_depth if raw_depth is None else raw_depth,
                ),
                dtype="float16",
            )
        else:
            scores_out.create_dataset(
                cov_stat, shape=(num_snps, output_depth), dtype="float16"
            )

    # SNP-gene pair-indexed stats (covgene/ and gene/)
    has_pair_stats = (covgene_stats or gene_stats) and genesnp_clusters is not None
    if has_pair_stats:
        # Collect all unique gene IDs from the gene clusters
        gene_ids = sorted(
            list(
                set(
                    gene.kv["gene_id"]
                    for gsc in genesnp_clusters
                    for gene in gsc.genes
                    if gsc.snps  # Only include clusters with SNPs
                )
            )
        )
        scores_out.create_dataset("gene_ids", data=np.array(gene_ids, "S"))

        # Map SNPs (by object, since IDs need not be unique) and genes to indexes
        snp_to_index = {id(snp): idx for idx, snp in enumerate(snps)}
        gene_to_index = {gene_id: idx for idx, gene_id in enumerate(gene_ids)}
        score_map_snp_idx = []
        score_map_gene_idx = []
        for gsc in genesnp_clusters:
            for snp_in_gsc in gsc.snps:
                for gene in gsc.genes:
                    score_map_snp_idx.append(snp_to_index[id(snp_in_gsc)])
                    score_map_gene_idx.append(gene_to_index[gene.kv["gene_id"]])

        snp_idx = scores_out.create_dataset(
            "snp_idx", data=score_map_snp_idx, dtype="int64"
        )
        snp_idx.attrs["by_row"] = True
        scores_out.create_dataset("gene_idx", data=np.array(score_map_gene_idx))

        num_pairs = len(score_map_snp_idx)

        covgene_out_depth = covgene_depth if covgene_depth is not None else output_depth
        for covgene_stat in covgene_stats:
            scores_out.create_dataset(
                covgene_stat,
                shape=(num_pairs, covgene_out_depth),
                dtype="float16",
                fillvalue=np.nan,
            )
        for gene_stat in gene_stats:
            scores_out.create_dataset(
                gene_stat,
                shape=(num_pairs, gene_depth),
                dtype="float16",
                fillvalue=np.nan,
            )

    return scores_out


def make_gene_bedt(genesnp_clusters):
    """Make a BedTool object for all gene sequences."""
    gene_bed_lines = []
    for gi, gsc in enumerate(genesnp_clusters):
        geneseq_start = max(0, gsc.start)
        gene_bed_lines.append("%s %d %d %d" % (gsc.chr, geneseq_start, gsc.end, gi))
    gene_bedt = pybedtools.BedTool("\n".join(gene_bed_lines), from_string=True)
    return gene_bedt


def make_snp_bedt(snps):
    """Make a BedTool object for all SNPs"""
    snp_bed_lines = []
    for si, snp in enumerate(snps):
        snp_bed_lines.append("%s %d %d %d" % (snp.chr, snp.pos - 1, snp.pos, si))
    snp_bedt = pybedtools.BedTool("\n".join(snp_bed_lines), from_string=True)
    return snp_bedt


def map_snps_genes(snps, genesnp_clusters):
    """Map SNPs to gene sequences."""
    geneseq_bedt = make_gene_bedt(genesnp_clusters)
    snp_bedt = make_snp_bedt(snps)

    for overlap in geneseq_bedt.intersect(snp_bedt, wa=True, wb=True):
        gchr, gstart, gend, gi, schr, spos, send, si = overlap
        gi, si = int(gi), int(si)
        genesnp_clusters[gi].add_snp(snps[si])


def stitch_preds(left, right, pos):
    """Join predictions left of pos with predictions from pos onward, per shift.

    Args:
        left [list of torch.Tensor]: TxL predictions supplying bins before pos.
        right [list of torch.Tensor]: TxL predictions supplying bins from pos on.
        pos (int): Variant bin.

    Returns:
        list of torch.Tensor: List of TxL prediction tensors
    """
    out = []
    for l, r in zip(left, right):
        p = max(0, min(pos, l.shape[1]))  # variant outside the output window
        out.append(torch.cat((l[:, :p], r[:, p:]), dim=1))
    return out


def realign_preds(ref, alt, pos, indel_size, stride):
    """Move the alternate's bins from pos onward by the nearest whole number of bins
    so they cover the reference's nucleotides, per shift. Ties (|indel_size| an odd
    multiple of stride / 2) round down: either choice leaves half a bin of offset.

    Bins without a counterpart, the inserted or deleted span and the alternate's far
    edge, take the reference's values, so they contribute no difference.

    Args:
        ref, alt [list of torch.Tensor]: TxL reference and alternate predictions.
        pos (int): Variant bin.
        indel_size (int): Alternate allele indel size (> 0 insertion, < 0 deletion).
        stride (int): Output bin width (nt).

    Returns:
        list of torch.Tensor: TxL alternate predictions in reference bin coordinates.
    """
    r = (abs(indel_size) + stride // 2 - 1) // stride
    out = []
    for rf, a in zip(ref, alt):
        L = a.shape[1]
        pos = max(0, min(pos, L))
        k = min(r, L - pos)
        if k == 0:
            out.append(a)
        elif indel_size > 0:  # alternate's downstream sequence sits k bins right
            out.append(torch.cat((a[:, :pos], a[:, pos + k :], rf[:, L - k :]), dim=1))
        else:  # alternate's downstream sequence sits k bins left
            out.append(
                torch.cat((a[:, :pos], rf[:, pos : pos + k], a[:, pos : L - k]), dim=1)
            )
    return out


def seq_flank(sc, shifts):
    """Flank (nt per side) that covers every ensemble and stitch shift of a
    cluster's alleles."""
    return max(abs(s) for s in shifts) + max(abs(snp.indel_size()) for snp in sc.snps)


def predict_allele(seqnn_model, x_1hot, shifts, head, targets_df, gene_masks=None):
    """Predict untransformed coverage and optional gene outputs at each shift.

    x_1hot carries equal flanks beyond the model's sequence length, at least
    as wide as every shift (seq_flank); each shift slices its input from them.

    Args:
        gene_masks (callable): Shift -> (gene_out_mask, gene_presence) in this
          allele's coordinates, or None for no gene head.

    Returns:
        (list of torch.Tensor, list of torch.Tensor): TxL coverage and gene predictions.
    """
    L = seqnn_model.seq_length
    flank, odd = divmod(x_1hot.shape[-1] - L, 2)
    assert not odd and flank >= max(map(abs, shifts)), "flanks must cover shifts"
    cov_preds, gene_preds = [], []
    for shift in shifts:
        gom, gp = gene_masks(shift) if gene_masks is not None else (None, None)
        x = x_1hot[..., flank - shift : flank - shift + L]
        output = seqnn_model(x, head, gene_out_mask=gom, gene_presence=gp)
        cov_preds.append(
            seqnn_model.untransform_fn(output.coverage.squeeze(0), targets_df)
        )
        if gom is not None and output.has_gene:
            gene_preds.append(output.gene.squeeze(0))
    return cov_preds, gene_preds


def predict_variant(
    predict,
    ref_1hot,
    alt_1hot,
    ref_cov,
    ref_gene,
    snp,
    snp_seq_bin,
    shifts,
    stitch,
    gene_masks=None,
    gom=None,
    output_stride=None,
):
    """Predict reference and alternate alleles, swapping outputs if snp.flipped.

    With stitch, predict the longer allele again at shifts - abs(indel_size).
    Join its original coverage before the variant bin to its shifted coverage
    from that bin onward, aligning downstream sequence with the shorter allele.
    Flanks sized by seq_flank prevent shifting and allele construction from
    introducing padding into model inputs; missing reference sequence remains
    N. Retain both shift sets for averaging the longer allele's gene outputs.

    Without stitch, if output_stride is provided, realign alternate coverage
    downstream of the variant by the nearest whole number of bins. Sub-bin
    offsets and differences in pooling boundaries remain.

    Args:
        predict (callable): (x_1hot, shifts, indel_size=0, var_pos=0) ->
          (coverage list, gene list); indel_size and var_pos frame the
          alternate's gene masks.
        ref_cov, ref_gene [list of torch.Tensor]: Reference predictions at shifts.
        gene_masks (callable): (shift, indel_size, var_pos) -> gene masks.
        gom (torch.Tensor): Reference-frame gene output mask, or None.
        output_stride (int): Output bin width, for realignment without stitch.

    Returns:
        rp_cov, ap_cov, rp_gene, ap_gene (gene None without gene predictions),
        and the gene output mask in the scored coordinates.
    """
    indel_size = snp.indel_size()
    alt_cov, alt_gene = predict(alt_1hot, shifts, indel_size, snp.pos)
    score_gom = gom
    if stitch and indel_size != 0:
        shifts2 = [shift - abs(indel_size) for shift in shifts]
        if indel_size > 0:
            alt_cov2, alt_gene2 = predict(alt_1hot, shifts2, indel_size, snp.pos)
            alt_cov = stitch_preds(alt_cov, alt_cov2, snp_seq_bin)
            alt_gene = alt_gene + alt_gene2
        else:
            ref_cov2, ref_gene2 = predict(ref_1hot, shifts2)
            ref_cov = stitch_preds(ref_cov, ref_cov2, snp_seq_bin)
            ref_gene = ref_gene + ref_gene2
            if gom is not None:
                score_gom, _ = gene_masks(0, indel_size, snp.pos)
    elif indel_size != 0 and output_stride:
        alt_cov = realign_preds(
            ref_cov, alt_cov, snp_seq_bin, indel_size, output_stride
        )

    if snp.flipped:
        ref_cov, alt_cov, ref_gene, alt_gene = alt_cov, ref_cov, alt_gene, ref_gene
    rp_gene = torch.stack(ref_gene) if ref_gene else None
    ap_gene = torch.stack(alt_gene) if alt_gene else None
    return torch.stack(ref_cov), torch.stack(alt_cov), rp_gene, ap_gene, score_gom


def _allele_intervals(gene, span=False, indel_size=0, var_pos=0):
    """Yield (start, end, offset) exon or span parts in allele coordinates."""
    down_start = var_pos + max(-indel_size, 0)
    for start, end in gene.intervals(span):
        parts = (
            [(start, end, 0)]
            if indel_size == 0
            else [
                (start, min(end, var_pos), 0),
                (max(start, down_start), end, indel_size),
            ]
        )
        for part in parts:
            if part[0] < part[1]:
                yield part


def allele_observed_bases(
    gene, seq_start, seq_len, span=False, indel_size=0, var_pos=0
):
    """Count exon or span bases overlapping [seq_start, seq_start + seq_len)."""
    total = 0
    for start, end, offset in _allele_intervals(gene, span, indel_size, var_pos):
        win_start = seq_start - offset
        total += max(0, min(end, win_start + seq_len) - max(start, win_start))
    return total


def score_gene_cov(
    rp_cov,
    ap_cov,
    gene,
    gene_mask,
    pstart,
    pred_length,
    output_stride,
    track_idx,
    covgene_stats,
    sum_tracks,
    span=False,
    indel_size=0,
    var_pos=0,
):
    """Compute coverage-based gene scores for one gene."""
    if not gene_mask.any():
        print(
            f"WARNING: {gene.kv['gene_id']} has no exon bins in the scored coordinates."
        )
        return {}
    if not covgene_stats:
        return {}
    rp_cov_gene = rp_cov[:, :, gene_mask][:, track_idx, :]
    ap_cov_gene = ap_cov[:, :, gene_mask][:, track_idx, :]
    exon_bins = (
        allele_observed_bases(gene, pstart, pred_length, span, indel_size, var_pos)
        / output_stride
    )
    return compute_scores_cov(
        rp_cov_gene,
        ap_cov_gene,
        covgene_stats,
        exon_bins=exon_bins,
        sum_tracks=sum_tracks[track_idx],
    )


def frame_gene_masks(
    gsc,
    output_stride,
    output_length,
    device,
    span=False,
    shift=0,
    indel_size=0,
    var_pos=0,
):
    """Gene output masks in the coordinates of a shifted allele sequence."""
    return build_gene_masks(
        gsc.genes,
        gsc.pstart,
        gsc.pend - gsc.pstart,
        output_stride,
        output_length,
        device,
        span=span,
        shift=shift,
        indel_size=indel_size,
        var_pos=var_pos,
    )


def write_quantiles(scores_out, snp_stats, norm_file=None):
    """Compute quantile values for each target and write to HDF5.

    Args:
        scores_out (h5py.File): Output HDF5 file.
        snp_stats [str]: List of SNP stats to compute.
        norm_file (str): Optional HDF5 file to use for normalization quantiles instead of current scores.
    """
    # define quantiles
    d_fine = 0.001
    d_coarse = 0.01
    quantiles_neg = np.arange(d_fine, 0.1, d_fine)
    quantiles_base = np.arange(0.1, 0.9, d_coarse)
    quantiles_pos = np.arange(0.9, 1, d_fine)

    # Create quantiles dataset (if not already present)
    quantiles = np.concatenate([quantiles_neg, quantiles_base, quantiles_pos])
    if "quantiles" not in scores_out:
        scores_out.create_dataset("quantiles", data=quantiles)

    for snp_stat in snp_stats:
        if snp_stat not in ("REF", "ALT", "cov/REF", "cov/ALT"):
            quantiles_key = f"{snp_stat}_quantiles"

            # Check if the dataset exists
            if snp_stat not in scores_out:
                raise KeyError(f"SNP stat '{snp_stat}' missing in quantile stage.")

            if norm_file is not None:
                if not os.path.exists(norm_file):
                    raise FileNotFoundError(
                        f"Normalization file not found: {norm_file}"
                    )

                # Use normalization file for quantile calculation
                with h5py.File(norm_file, "r") as norm_h5:
                    if snp_stat not in norm_h5:
                        raise KeyError(
                            f"SNP statistic '{snp_stat}' not found in normalization file {norm_file}"
                        )

                    score_q = norm_h5[quantiles_key][:]
            elif len(scores_out[snp_stat]) == 0:
                score_q = np.full(
                    (scores_out[snp_stat].shape[1], len(quantiles)), np.nan
                )
            else:
                # compute quantiles from current scores
                score_q = np.nanquantile(scores_out[snp_stat], quantiles, axis=0).T

            # convert to float16 and save
            score_q = score_q.astype("float16")
            scores_out.create_dataset(quantiles_key, data=score_q, dtype="float16")


class GeneSNPCluster(SNPCluster):
    def __init__(self):
        super().__init__()
        self.genes = []

    def add_gene(self, gene):
        """Add gene to cluster."""
        self.genes.append(gene)

    def delimit(self, seq_len, crop=0):
        """Delimit sequence boundaries."""
        self.chr = self.genes[0].chrom
        midp = int(np.mean([g.midpoint() for g in self.genes]))
        self.start = midp - seq_len // 2
        self.end = self.start + seq_len
        self.pstart = self.start + crop
        self.pend = self.end - crop


def build_gene_masks(
    genes,
    pred_start,
    pred_length,
    output_stride,
    output_length,
    device,
    span=False,
    shift=0,
    indel_size=0,
    var_pos=0,
):
    """Construct gene_out_mask and gene_presence tensors.

    Masks index into the prediction region (post-crop), where bin 0
    corresponds to pred_start. Shifting a sequence by shift moves every genomic
    position shift nt. An alternate allele also moves positions downstream of
    the variant by indel_size nt, and deleted positions have no coordinates.
    Used for both gene head inference and coverage gene-slicing.

    Args:
        genes (list[Gene]): Gene objects overlapping the sequence.
        pred_start (int): Genomic start of prediction region (seq_start + crop).
        pred_length (int): Prediction region length in bp (seq_length - 2*crop).
        output_stride (int): Model output stride in bp.
        output_length (int): Number of output bins.
        device: Torch device.
        span (bool): Use gene span instead of exons.
        shift (int): Sequence shift.
        indel_size (int): Alternate allele indel size, or 0 for the reference.
        var_pos (int): Variant VCF position (1-based anchor), i.e. the 0-based
          start of sequence downstream of the anchor.

    Returns:
        gene_out_mask: (1, num_genes, output_length) bool tensor.
        gene_presence: (1, num_genes) bool tensor.
    """
    num_genes = len(genes)
    gene_out_mask = torch.zeros(
        1, num_genes, output_length, dtype=torch.bool, device=device
    )
    for gi, gene in enumerate(genes):
        for part_start, part_end, offset in _allele_intervals(
            gene, span, indel_size, var_pos
        ):
            slice_start, slice_end = interval_output_slice(
                part_start,
                part_end,
                pred_start - shift - offset,
                pred_length,
                output_stride,
                majority_overlap=False,
            )
            gene_out_mask[0, gi, slice_start:slice_end] = True
    return gene_out_mask, gene_out_mask.any(dim=-1)
