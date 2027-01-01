#!/usr/bin/env python
# Copyright 2017 Calico Life Sciences LLC

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     https://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================
"""Compare query species sequences against pre-partitioned target splits using pairwise GFF3 alignments."""

import argparse
from collections import deque
import gzip
import os
import random
import re

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import pyranges as pr

from baskerville import data

_GFF_COLS = [
    "chrom_t",
    "source",
    "alignment_type",
    "start_t",
    "end_t",
    "feat1",
    "strand",
    "feat2",
    "id_str",
]
_ALIGN_COLS = [
    "chrom_t",
    "start_t",
    "end_t",
    "chrom_q",
    "start_q",
    "end_q",
    "pct_identity_gap",
    "pct_identity_ungap",
    "num_ident",
    "alignment_size",
]
_FOLD_RE = re.compile(r"^fold(\d+)$")
_SPLIT_ORDER = {"train": 0, "valid": 1, "test": 2}


def _load_chrom_alias(alias_file: str) -> dict[str, str]:
    alias_dict: dict[str, str] = {}
    with open(alias_file, "rt") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                alias_dict[parts[0]] = parts[1]
    return alias_dict


def _load_alignment_gff(
    align_gff_file: str,
    min_align_size: int,
    min_pct_ident: float,
    break_align_size: int | None,
) -> pd.DataFrame:
    opener = gzip.open if align_gff_file.endswith(".gz") else open
    skip_rows = 0
    has_data = False
    with opener(align_gff_file, "rt") as f:
        for line in f:
            if line.lstrip().startswith("#"):
                skip_rows += 1
            elif line.strip():
                has_data = True
                break
            else:
                skip_rows += 1

    if not has_data:
        return pd.DataFrame(columns=_ALIGN_COLS)

    gff_df = pd.read_csv(
        align_gff_file,
        sep="\t",
        skiprows=skip_rows,
        names=_GFF_COLS,
    )
    if gff_df.empty:
        return pd.DataFrame(columns=_ALIGN_COLS)

    # keep only GFF3 match records
    chrom_col = gff_df["chrom_t"]
    gff_df = gff_df.loc[
        chrom_col.notna()
        & ~chrom_col.astype(str).str.lstrip().str.startswith("#")
        & (gff_df["alignment_type"] == "match")
    ].copy()
    if gff_df.empty:
        return pd.DataFrame(columns=_ALIGN_COLS)

    gff_df["start_t"] = gff_df["start_t"].astype(int)
    gff_df["end_t"] = gff_df["end_t"].astype(int)

    id_col = gff_df["id_str"].astype(str)
    target_parts = id_col.apply(lambda x: x.split(";Target=")[1].split(" "))
    gff_df["chrom_q"] = target_parts.apply(lambda p: p[0])
    gff_df["start_q"] = target_parts.apply(lambda p: int(p[1]))
    gff_df["end_q"] = target_parts.apply(lambda p: int(p[2]))
    gff_df["num_ident"] = id_col.apply(
        lambda x: int(x.split("num_ident=")[1].split(";")[0])
    )
    gff_df["pct_identity_gap"] = id_col.apply(
        lambda x: float(x.split("pct_identity_gap=")[1].split(";")[0])
    )
    gff_df["pct_identity_ungap"] = id_col.apply(
        lambda x: float(x.split("pct_identity_ungap=")[1].split(";")[0])
    )
    gff_df["reciprocity"] = id_col.apply(
        lambda x: int(x.split("reciprocity=")[1].split(";")[0])
    )

    def _get_gap_str(row):
        if ";Gap=" in row["id_str"]:
            return row["id_str"].split(";Gap=")[1].split(";")[0]
        return "M" + str(row["end_t"] - row["start_t"] + 1)

    gff_df["gap_str"] = gff_df.apply(_get_gap_str, axis=1)

    pct_gap = gff_df["pct_identity_gap"]
    aln_size = np.where(pct_gap > 0, gff_df["num_ident"] / (pct_gap / 100.0), 0.0)
    gff_df["alignment_size"] = np.nan_to_num(aln_size, nan=0.0).astype(int)

    # filter on reciprocal matches, alignment size, and identity
    gff_df = gff_df.loc[
        (gff_df["reciprocity"] == 3)
        & (gff_df["alignment_type"] == "match")
        & (gff_df["alignment_size"] >= min_align_size)
        & (gff_df["pct_identity_gap"] >= float(min_pct_ident))
    ].copy()

    if gff_df.empty:
        return pd.DataFrame(columns=_ALIGN_COLS)

    gff_df = (
        gff_df[
            [
                "chrom_t",
                "start_t",
                "end_t",
                "chrom_q",
                "start_q",
                "end_q",
                "strand",
                "gap_str",
                "pct_identity_gap",
                "pct_identity_ungap",
                "num_ident",
                "alignment_size",
            ]
        ]
        .copy()
        .reset_index(drop=True)
    )

    if break_align_size is None:
        return gff_df[_ALIGN_COLS].copy()

    gff_rows = []
    for _, row in gff_df.iterrows():
        if row["end_t"] - row["start_t"] + 1 <= break_align_size:
            gff_rows.append([row[c] for c in _ALIGN_COLS])
        else:
            if row["strand"] == "+":
                sub_alignments = _break_large_alignment_sense(
                    row, break_align_size=break_align_size
                )
            elif row["strand"] == "-":
                sub_alignments = _break_large_alignment_antisense(
                    row, break_align_size=break_align_size
                )
            else:
                sub_alignments = []
            for aln in sub_alignments:
                gff_rows.append([aln[c] for c in _ALIGN_COLS])

    return pd.DataFrame(gff_rows, columns=_ALIGN_COLS)


def _label_sort_key(label: str) -> tuple[int, int, str]:
    match = _FOLD_RE.match(label)
    if match:
        return (0, int(match.group(1)), "")
    if label in _SPLIT_ORDER:
        return (1, _SPLIT_ORDER[label], "")
    if label == "free":
        return (3, 0, "")
    return (2, 0, label)


def _plot_label_counts(labels: np.ndarray, title: str, out_path: str) -> None:
    fig = Figure(figsize=(8, 4))
    ax = fig.subplots()
    if len(labels) > 0:
        unique_labels, label_counts = np.unique(labels, return_counts=True)
        sort_index = np.argsort(label_counts)[::-1][:32]
        unique_labels = unique_labels[sort_index]
        label_counts = label_counts[sort_index]
        positions = np.arange(unique_labels.shape[0])
        ax.bar(
            positions,
            label_counts,
            edgecolor="black",
            color="deepskyblue",
            linewidth=1,
        )
        ax.set_xticks(positions)
        ax.set_xticklabels(unique_labels.tolist(), fontsize=10, rotation=90)
    ax.tick_params(axis="y", labelsize=10)
    ax.set_ylabel("# of sequences", fontsize=10)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare sequences from a query species to pre-partitioned "
            "train/valid/test or fold splits of a target species, restricting "
            "homologous sequence leakage."
        )
    )
    parser.add_argument(
        "-a",
        dest="genome_label",
        default=None,
        help="Genome label for query species [Default: %(default)s]",
    )
    parser.add_argument(
        "-c",
        "--crop",
        dest="crop_bp",
        default=0,
        type=int,
        help="Crop bp off each end [Default: %(default)s]",
    )
    parser.add_argument(
        "-g",
        dest="gap_file",
        default=None,
        help="Assembly gaps BED file [Default: %(default)s]",
    )
    parser.add_argument(
        "-l",
        dest="seq_length",
        default=131072,
        type=int,
        help="Sequence length [Default: %(default)s]",
    )
    parser.add_argument(
        "-o",
        dest="out_dir",
        default="align_out",
        help="Output directory [Default: %(default)s]",
    )
    parser.add_argument(
        "-s",
        dest="sample_pct",
        default=1.0,
        type=float,
        help="Down-sample the segments [Default: %(default)s]",
    )
    parser.add_argument(
        "--seed",
        dest="seed",
        default=44,
        type=int,
        help="Random seed [Default: %(default)s]",
    )
    parser.add_argument(
        "--snap",
        dest="snap",
        default=1,
        type=int,
        help="Snap sequences to multiple of this value [Default: %(default)s]",
    )
    parser.add_argument(
        "--stride",
        dest="stride",
        default=1.0,
        type=float,
        help="Stride to advance query sequences [Default: seq_length]",
    )
    parser.add_argument(
        "-u",
        dest="umap_bed",
        default=None,
        help="Genome unmappable segments BED to filter sequences",
    )
    parser.add_argument(
        "--umap_t",
        dest="umap_t",
        default=0.5,
        type=float,
        help="Remove sequences with more than this unmappable bin fraction [Default: %(default)s]",
    )
    parser.add_argument(
        "--chrom_alias",
        dest="chrom_alias_file",
        default=None,
        help="Chromosome alias TSV file for target species",
    )
    parser.add_argument(
        "--q_chrom_alias",
        dest="query_chrom_alias_file",
        default=None,
        help="Chromosome alias TSV file for query species",
    )
    parser.add_argument(
        "-w",
        dest="pool_width",
        default=32,
        type=int,
        help="Sum pool width [Default: %(default)s]",
    )
    parser.add_argument(
        "--query_bed",
        dest="query_bed_file",
        default=None,
        help="Pre-generated query sequence BED file",
    )
    parser.add_argument(
        "--tel",
        dest="telomere_crop_bp",
        default=131072,
        type=int,
        help="Crop this many bp from each chromosome end [Default: %(default)s]",
    )
    parser.add_argument(
        "--min_pct",
        dest="min_pct_ident",
        default=10.0,
        type=float,
        help="Minimum alignment percent identity [Default: %(default)s]",
    )
    parser.add_argument(
        "--min_aln",
        dest="min_align_size",
        default=16384,
        type=int,
        help="Minimum alignment bp size [Default: %(default)s]",
    )
    parser.add_argument(
        "--break_aln",
        dest="break_align_size",
        default=None,
        type=int,
        help="Break alignments down to this target size [Default: %(default)s]",
    )
    parser.add_argument(
        "--t_olap_min",
        dest="t_olap_min",
        default=16384,
        type=int,
        help="Minimum alignment overlap with target sequence window [Default: %(default)s]",
    )
    parser.add_argument(
        "--q_olap_min",
        dest="q_olap_min",
        default=16384,
        type=int,
        help="Minimum alignment overlap with query sequence window [Default: %(default)s]",
    )
    parser.add_argument(
        "--shared_olap_min",
        dest="shared_olap_min",
        default=32768,
        type=int,
        help="Minimum aggregated overlap between query and target windows [Default: %(default)s]",
    )
    parser.add_argument(
        "--max_chrom_size",
        dest="max_chrom_size",
        default=568000000,
        type=int,
        help="Maximum chromosome size (to avoid integer overflow) [Default: %(default)s]",
    )
    parser.add_argument(
        "--keep_multi_olap",
        dest="keep_multi_olap",
        default=False,
        action="store_true",
        help="Keep query sequences matching multiple target fold labels [Default: %(default)s]",
    )
    parser.add_argument(
        "--keep_free",
        dest="keep_free",
        default=False,
        action="store_true",
        help="Keep query sequences without any target overlap [Default: %(default)s]",
    )
    parser.add_argument(
        "align_gff_file",
        help="Pairwise genome alignment GFF3 file (plain or .gz)",
        metavar="align_gff3",
    )
    parser.add_argument(
        "sequences_bed_file",
        help="Target species pre-partitioned sequences BED file",
        metavar="target_sequences_bed",
    )
    parser.add_argument(
        "fasta_file",
        help="Query species genome FASTA or chromosome lengths file",
        metavar="query_fasta_file",
    )
    return parser


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)

    align_gff_file = args.align_gff_file
    sequences_bed_file = args.sequences_bed_file
    fasta_file = args.fasta_file

    random.seed(args.seed)
    np.random.seed(args.seed)

    # transform proportion stride to base pairs
    if args.stride <= 1:
        print("stride %.f" % args.stride, end="")
        args.stride = args.stride * args.seq_length
        print(" converted to %f" % args.stride)
    args.stride = int(np.round(args.stride))

    if args.snap is not None:
        if np.mod(args.seq_length, args.snap) != 0:
            raise ValueError("seq_length must be a multiple of snap")
        if np.mod(args.stride, args.snap) != 0:
            raise ValueError("stride must be a multiple of snap")

    os.makedirs(args.out_dir, exist_ok=True)
    genome_out_dir = (
        os.path.join(args.out_dir, args.genome_label)
        if args.genome_label
        else args.out_dir
    )
    os.makedirs(genome_out_dir, exist_ok=True)
    title_label = args.genome_label or "query"

    seq_tlength = args.seq_length - 2 * args.crop_bp

    # define genomic contigs
    contigs = None
    if args.query_bed_file is None:
        genome_chr_contigs = data.load_chromosomes(fasta_file)

        genome_chr_contigs_trim = {}
        for chrom in genome_chr_contigs:
            contig = genome_chr_contigs[chrom][0]
            if args.telomere_crop_bp is not None:
                genome_chr_contigs_trim[chrom] = [
                    (
                        min(args.telomere_crop_bp, contig[1]),
                        min(
                            max(contig[1] - args.telomere_crop_bp, 0),
                            args.max_chrom_size,
                        ),
                    )
                ]
            else:
                genome_chr_contigs_trim[chrom] = [
                    (contig[0], min(contig[1], args.max_chrom_size))
                ]

        genome_chr_contigs = {
            ctg: genome_chr_contigs_trim[ctg]
            for ctg in genome_chr_contigs_trim
            if genome_chr_contigs_trim[ctg][0][1] - genome_chr_contigs_trim[ctg][0][0]
            >= 2 * args.seq_length
        }

        if args.gap_file is not None:
            genome_chr_contigs = data.split_contigs(genome_chr_contigs, args.gap_file)

        contigs = [
            data.Contig(0, chrom, ctg_start, ctg_end)
            for chrom in genome_chr_contigs
            for ctg_start, ctg_end in genome_chr_contigs[chrom]
            if ctg_end - ctg_start >= 2 * args.seq_length
        ]

        ctg_bed_file = os.path.join(genome_out_dir, "contigs.bed")
        data.write_seqs_bed(ctg_bed_file, contigs)

    # load sequence BED for target species
    seq_df = pd.read_csv(
        sequences_bed_file, names=["chrom", "start", "end", "label"], sep="\t"
    )
    seq_df["start"] -= args.crop_bp
    seq_df["end"] += args.crop_bp

    if args.chrom_alias_file is not None:
        target_dict = _load_chrom_alias(args.chrom_alias_file)
        seq_df["chrom"] = seq_df["chrom"].map(lambda c: target_dict.get(c, c))

    # load pairwise alignment GFF3
    gff_df = _load_alignment_gff(
        align_gff_file,
        min_align_size=args.min_align_size,
        min_pct_ident=args.min_pct_ident,
        break_align_size=args.break_align_size,
    )

    # define query model sequences
    if args.query_bed_file is None:
        chroms = []
        starts = []
        ends = []
        for ctg in contigs:
            seq_start = int(np.ceil(ctg.start / args.snap) * args.snap) + args.crop_bp
            seq_end = seq_start + seq_tlength
            while seq_end < ctg.end - args.crop_bp:
                chroms.append(ctg.chr)
                starts.append(seq_start)
                ends.append(seq_end)
                seq_start += args.stride
                seq_end += args.stride
        seq_df_q = pd.DataFrame({"chrom": chroms, "start": starts, "end": ends})
    else:
        seq_df_q = pd.read_csv(
            args.query_bed_file, names=["chrom", "start", "end", "label1"], sep="\t"
        )
        seq_df_q["chrom_orig"] = seq_df_q["chrom"]
        if args.query_chrom_alias_file is not None:
            query_dict = _load_chrom_alias(args.query_chrom_alias_file)
            seq_df_q["chrom"] = seq_df_q["chrom"].map(lambda c: query_dict.get(c, c))
        seq_df_q = seq_df_q[["chrom", "start", "end", "chrom_orig", "label1"]].copy()

    seq_df_q["start"] -= args.crop_bp
    seq_df_q["end"] += args.crop_bp

    # intersect query and target windows through GFF3 alignments
    seq_df["target_id"] = (
        seq_df["chrom"]
        + "_"
        + seq_df["start"].astype(str)
        + "_"
        + seq_df["end"].astype(str)
    )
    seq_df_q["query_id"] = (
        seq_df_q["chrom"]
        + "_"
        + seq_df_q["start"].astype(str)
        + "_"
        + seq_df_q["end"].astype(str)
    )

    overlap_dict: dict[str, list[str]] = {}
    if not gff_df.empty and not seq_df.empty and not seq_df_q.empty:
        gff_df["align_id"] = (
            gff_df["chrom_t"]
            + "_"
            + gff_df["start_t"].astype(str)
            + "_"
            + gff_df["end_t"].astype(str)
            + "_"
            + gff_df["chrom_q"]
            + "_"
            + gff_df["start_q"].astype(str)
            + "_"
            + gff_df["end_q"].astype(str)
        )

        seq_pr_t = pr.PyRanges(
            seq_df.rename(
                columns={"chrom": "Chromosome", "start": "Start", "end": "End"}
            )
        )
        seq_pr_q = pr.PyRanges(
            seq_df_q.rename(
                columns={"chrom": "Chromosome", "start": "Start", "end": "End"}
            )
        )
        gff_pr_t = pr.PyRanges(
            gff_df.rename(
                columns={"chrom_t": "Chromosome", "start_t": "Start", "end_t": "End"}
            )
        )
        gff_pr_q = pr.PyRanges(
            gff_df.rename(
                columns={"chrom_q": "Chromosome", "start_q": "Start", "end_q": "End"}
            )
        )

        seq_gff_df_t = seq_pr_t.join(gff_pr_t, strandedness=False).df
        seq_gff_df_q = seq_pr_q.join(gff_pr_q, strandedness=False).df

        if not seq_gff_df_t.empty and not seq_gff_df_q.empty:
            seq_gff_df_t["overlap"] = np.maximum(
                0,
                np.minimum(seq_gff_df_t["End"], seq_gff_df_t["End_b"])
                - np.maximum(seq_gff_df_t["Start"], seq_gff_df_t["Start_b"]),
            )
            seq_gff_df_q["overlap"] = np.maximum(
                0,
                np.minimum(seq_gff_df_q["End"], seq_gff_df_q["End_b"])
                - np.maximum(seq_gff_df_q["Start"], seq_gff_df_q["Start_b"]),
            )

            seq_gff_df_t = (
                seq_gff_df_t.loc[seq_gff_df_t["overlap"] >= args.t_olap_min]
                .copy()
                .reset_index(drop=True)
            )
            seq_gff_df_q = (
                seq_gff_df_q.loc[seq_gff_df_q["overlap"] >= args.q_olap_min]
                .copy()
                .reset_index(drop=True)
            )

        if not seq_gff_df_t.empty and not seq_gff_df_q.empty:
            seq_gff_df_t = seq_gff_df_t.rename(
                columns={
                    "Chromosome": "chrom",
                    "Start": "start",
                    "End": "end",
                    "Start_b": "start_t",
                    "End_b": "end_t",
                    "overlap": "overlap_t",
                }
            )[
                [
                    "chrom",
                    "start",
                    "end",
                    "label",
                    "target_id",
                    "pct_identity_gap",
                    "pct_identity_ungap",
                    "num_ident",
                    "alignment_size",
                    "align_id",
                    "overlap_t",
                ]
            ].reset_index(drop=True)

            seq_gff_df_q = seq_gff_df_q.rename(
                columns={
                    "Chromosome": "chrom",
                    "Start": "start",
                    "End": "end",
                    "Start_b": "start_q",
                    "End_b": "end_q",
                    "overlap": "overlap_q",
                }
            )[
                ["chrom", "start", "end", "query_id", "align_id", "overlap_q"]
            ].reset_index(drop=True)

            seq_gff_df = (
                seq_gff_df_q.merge(
                    seq_gff_df_t,
                    on="align_id",
                    suffixes=("", "_t"),
                    how="inner",
                )
                .copy()
                .reset_index(drop=True)
            )

            if not seq_gff_df.empty:
                seq_gff_df["min_overlap"] = np.minimum(
                    seq_gff_df["overlap_q"].values, seq_gff_df["overlap_t"].values
                )
                seq_gff_df_agg = (
                    seq_gff_df.groupby(["query_id", "target_id"])
                    .agg(
                        {
                            "label": "first",
                            "pct_identity_gap": "first",
                            "pct_identity_ungap": "first",
                            "num_ident": "first",
                            "alignment_size": "first",
                            "min_overlap": "sum",
                        }
                    )
                    .reset_index()
                )
                seq_gff_df_agg = seq_gff_df_agg.loc[
                    seq_gff_df_agg["min_overlap"] >= args.shared_olap_min
                ].reset_index(drop=True)

                for _, row in seq_gff_df_agg.iterrows():
                    overlap_dict.setdefault(row["query_id"], []).append(row["label"])
                for query_id in overlap_dict:
                    overlap_dict[query_id] = sorted(set(overlap_dict[query_id]))

    seq_df_q["label"] = [
        ",".join(overlap_dict[qid]) if qid in overlap_dict else "free"
        for qid in seq_df_q["query_id"]
    ]
    seq_df_q = seq_df_q.drop(columns=["query_id"]).reset_index(drop=True)

    # merge with pre-existing labels when starting from --query_bed
    if "label1" in seq_df_q.columns:
        merged_labels = []
        for _, row in seq_df_q.iterrows():
            parts = [str(row["label1"])]
            if row["label"] != "free":
                parts.extend(row["label"].split(","))
            merged_labels.append(",".join(sorted(set(parts))))
        seq_df_q["label"] = merged_labels

    # restore original chromosome names when starting from --query_bed
    if "chrom_orig" in seq_df_q.columns:
        seq_df_q["chrom"] = seq_df_q["chrom_orig"]

    if not args.keep_multi_olap:
        seq_df_q = seq_df_q.loc[~seq_df_q["label"].str.contains(",")].reset_index(
            drop=True
        )
    if not args.keep_free:
        seq_df_q = seq_df_q.loc[seq_df_q["label"] != "free"].reset_index(drop=True)

    # plot overlap label distributions
    _plot_label_counts(
        seq_df_q["label"].values,
        f"reference vs {title_label}",
        os.path.join(genome_out_dir, "overlap.png"),
    )
    nonfree_labels = seq_df_q.loc[seq_df_q["label"] != "free", "label"].values
    _plot_label_counts(
        nonfree_labels,
        f"reference vs {title_label} (without free rows)",
        os.path.join(genome_out_dir, "overlap_nonfree.png"),
    )

    if args.query_bed_file is None and not seq_df_q.empty:
        shuffle_index = np.arange(len(seq_df_q), dtype="int32")
        np.random.shuffle(shuffle_index)
        seq_df_q["shuffle_index"] = shuffle_index
        seq_df_q["label_sort"] = seq_df_q["label"].map(_label_sort_key)
        seq_df_q = (
            seq_df_q.sort_values(by=["label_sort", "shuffle_index"], ascending=True)
            .drop(columns=["label_sort", "shuffle_index"])
            .reset_index(drop=True)
        )
        if args.sample_pct < 1.0:
            seq_df_q = seq_df_q.iloc[
                : int(args.sample_pct * len(seq_df_q))
            ].reset_index(drop=True)

    # re-crop
    seq_df_q["start"] += args.crop_bp
    seq_df_q["end"] -= args.crop_bp

    mseqs = [
        data.ModelSeq(0, row["chrom"], int(row["start"]), int(row["end"]), row["label"])
        for _, row in seq_df_q.iterrows()
    ]

    # filter for sufficient mappability
    if args.umap_bed is not None:
        mseqs_unmap = data.annotate_unmap(
            mseqs, args.umap_bed, seq_tlength, args.pool_width
        )
        mseqs_map_mask = mseqs_unmap.mean(axis=1, dtype="float64") < args.umap_t
        mseqs = [mseqs[si] for si in range(len(mseqs)) if mseqs_map_mask[si]]
        mseqs_unmap = mseqs_unmap[mseqs_map_mask, :]

        unmap_npy_file = os.path.join(genome_out_dir, "mseqs_unmap.npy")
        if os.path.isfile(unmap_npy_file):
            os.rename(
                unmap_npy_file, os.path.join(genome_out_dir, "mseqs_unmap_orig.npy")
            )
        np.save(unmap_npy_file, mseqs_unmap)

    seqs_bed_file = os.path.join(genome_out_dir, "sequences.bed")
    if os.path.isfile(seqs_bed_file):
        os.rename(seqs_bed_file, os.path.join(genome_out_dir, "sequences_orig.bed"))
    data.write_seqs_bed(seqs_bed_file, mseqs, True)


def _break_large_alignment_sense(row, break_align_size=131072):
    """Split a large same-strand alignment into sub-alignments up to break_align_size."""
    gap_deque = deque(row["gap_str"].split(" "))
    alignments = []
    align_remainder = row["end_t"] - row["start_t"] + 1
    start_t = row["start_t"]
    start_q = row["start_q"]

    while gap_deque:
        end_t = start_t
        end_q = start_q
        new_gap = []

        while gap_deque and (
            end_t - start_t <= break_align_size
            or (align_remainder - (end_t - start_t)) <= break_align_size // 4
        ):
            align_symbol = gap_deque.popleft()
            if align_symbol[0] == "M":
                step = int(align_symbol[1:])
                end_t += step
                end_q += step
            elif align_symbol[0] == "D":
                end_t += int(align_symbol[1:])
            elif align_symbol[0] == "I":
                end_q += int(align_symbol[1:])
            new_gap.append(align_symbol)

        n_matches = sum(int(s[1:]) for s in new_gap if s[0] == "M")
        n_mismatches = sum(int(s[1:]) for s in new_gap if s[0] in ("D", "I"))
        alignment_size = n_matches + n_mismatches
        num_ident = int((row["pct_identity_ungap"] / 100.0) * n_matches)

        alignments.append(
            {
                "chrom_t": row["chrom_t"],
                "start_t": start_t,
                "end_t": end_t - 1,
                "chrom_q": row["chrom_q"],
                "start_q": start_q,
                "end_q": end_q - 1,
                "strand": row["strand"],
                "gap_str": " ".join(new_gap),
                "pct_identity_gap": row["pct_identity_gap"],
                "pct_identity_ungap": row["pct_identity_ungap"],
                "num_ident": num_ident,
                "alignment_size": alignment_size,
                "align_id": (
                    f"{row['chrom_t']}_{start_t}_{end_t - 1}_"
                    f"{row['chrom_q']}_{start_q}_{end_q - 1}"
                ),
            }
        )
        align_remainder -= end_t - start_t
        start_t = end_t
        start_q = end_q

    return alignments


def _break_large_alignment_antisense(row, break_align_size=131072):
    """Split a large opposite-strand alignment into sub-alignments up to break_align_size."""
    gap_deque = deque(row["gap_str"].split(" "))
    alignments = []
    align_remainder = row["end_t"] - row["start_t"] + 1
    start_t = row["start_t"]
    end_q = row["end_q"]

    while gap_deque:
        end_t = start_t
        start_q = end_q
        new_gap = []

        while gap_deque and (
            end_t - start_t <= break_align_size
            or (align_remainder - (end_t - start_t)) <= break_align_size // 4
        ):
            align_symbol = gap_deque.popleft()
            if align_symbol[0] == "M":
                step = int(align_symbol[1:])
                end_t += step
                start_q -= step
            elif align_symbol[0] == "D":
                end_t += int(align_symbol[1:])
            elif align_symbol[0] == "I":
                start_q -= int(align_symbol[1:])
            new_gap.append(align_symbol)

        n_matches = sum(int(s[1:]) for s in new_gap if s[0] == "M")
        n_mismatches = sum(int(s[1:]) for s in new_gap if s[0] in ("D", "I"))
        alignment_size = n_matches + n_mismatches
        num_ident = int((row["pct_identity_ungap"] / 100.0) * n_matches)

        alignments.append(
            {
                "chrom_t": row["chrom_t"],
                "start_t": start_t,
                "end_t": end_t - 1,
                "chrom_q": row["chrom_q"],
                "start_q": start_q + 1,
                "end_q": end_q,
                "strand": row["strand"],
                "gap_str": " ".join(new_gap),
                "pct_identity_gap": row["pct_identity_gap"],
                "pct_identity_ungap": row["pct_identity_ungap"],
                "num_ident": num_ident,
                "alignment_size": alignment_size,
                "align_id": (
                    f"{row['chrom_t']}_{start_t}_{end_t - 1}_"
                    f"{row['chrom_q']}_{start_q + 1}_{end_q}"
                ),
            }
        )
        align_remainder -= end_t - start_t
        start_t = end_t
        end_q = start_q

    return alignments


if __name__ == "__main__":
    main()
