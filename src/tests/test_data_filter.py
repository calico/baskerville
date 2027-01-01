"""Tests for hound_data_filter cross-species homology split filtering."""

import gzip
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from baskerville.scripts import hound_data_filter

needs_bedtools = pytest.mark.skipif(
    shutil.which("bedtools") is None, reason="requires bedtools"
)


def _gff_line(
    chrom_t: str,
    start_t: int,
    end_t: int,
    chrom_q: str,
    start_q: int,
    end_q: int,
    *,
    strand: str = "+",
    pct_gap: float = 80.0,
    pct_ungap: float = 85.0,
    num_ident: int = 800,
    reciprocity: int = 3,
    alignment_type: str = "match",
    gap: str | None = None,
) -> str:
    attrs = (
        f"ID=m1;num_ident={num_ident};pct_identity_gap={pct_gap};"
        f"pct_identity_ungap={pct_ungap};reciprocity={reciprocity};"
        f"Target={chrom_q} {start_q} {end_q} {strand}"
    )
    if gap is not None:
        attrs += f";Gap={gap}"
    return (
        f"{chrom_t}\talign\t{alignment_type}\t{start_t}\t{end_t}\t.\t{strand}\t.\t"
        f"{attrs}\n"
    )


def _write_chrom_sizes(path: Path, chroms: list[tuple[str, int]]) -> Path:
    path.write_text("".join(f"{c}\t{length}\n" for c, length in chroms))
    return path


def test_cross_species_tiling_and_overlap_filters(tmp_path):
    """Tiles query genome, transfers target fold labels, and filters multi-fold/free windows."""
    # Contig [0, 5000) yields 4 windows [0, 1000)..[3000, 4000) because seq_end < ctg.end.
    query_sizes = _write_chrom_sizes(tmp_path / "query.sizes", [("qchr1", 5000)])
    target_bed = tmp_path / "target.bed"
    target_bed.write_text(
        "tchr1\t0\t1000\tfold0\ntchr1\t1000\t2000\tfold1\ntchr1\t2000\t3000\tfold2\n"
    )

    gff = tmp_path / "align.gff3"
    gff.write_text(
        "##gff-version 3\n"
        # non-match feature (ignored)
        + "tchr1\tRefSeq\tregion\t1\t3000\t.\t+\t.\tID=region1\n"
        # q[0,1000) -> fold0 (kept)
        + _gff_line("tchr1", 100, 900, "qchr1", 100, 900, num_ident=640)
        # mid-file directive (ignored)
        + "###\n"
        # q[1000,2000) -> fold0 + fold1 (multi-fold)
        + _gff_line("tchr1", 200, 800, "qchr1", 1100, 1700, num_ident=480)
        + _gff_line("tchr1", 1100, 1700, "qchr1", 1200, 1800, num_ident=480)
        # q[2000,3000) -> reciprocity=1 (ignored -> free)
        + _gff_line(
            "tchr1", 2100, 2900, "qchr1", 2100, 2900, num_ident=640, reciprocity=1
        )
        # q[3000,4000) -> pct_gap=5.0 (ignored -> free)
        + _gff_line("tchr1", 2100, 2900, "qchr1", 3100, 3900, num_ident=40, pct_gap=5.0)
    )

    common_args = [
        "-l",
        "1000",
        "--stride",
        "1000",
        "--tel",
        "0",
        "--min_aln",
        "200",
        "--t_olap_min",
        "200",
        "--q_olap_min",
        "200",
        "--shared_olap_min",
        "200",
        "-w",
        "10",
    ]

    # Default: drop multi-fold and free windows
    out_strict = tmp_path / "strict"
    hound_data_filter.main(
        [
            *common_args,
            "-a",
            "sp1",
            "-o",
            str(out_strict),
            str(gff),
            str(target_bed),
            str(query_sizes),
        ]
    )
    sp_dir = out_strict / "sp1"
    assert (sp_dir / "contigs.bed").is_file()
    assert (sp_dir / "overlap.png").is_file()
    assert (sp_dir / "overlap_nonfree.png").is_file()
    strict_df = pd.read_csv(
        sp_dir / "sequences.bed", sep="\t", names=["chrom", "start", "end", "label"]
    )
    assert strict_df[["start", "end", "label"]].to_dict("records") == [
        {"start": 0, "end": 1000, "label": "fold0"}
    ]

    # Keep multi-fold and free windows; omitting -a writes directly into -o
    out_keep = tmp_path / "keep_all"
    hound_data_filter.main(
        [
            *common_args,
            "--keep_multi_olap",
            "--keep_free",
            "-o",
            str(out_keep),
            str(gff),
            str(target_bed),
            str(query_sizes),
        ]
    )
    assert not (out_keep / "None").exists()
    keep_df = pd.read_csv(
        out_keep / "sequences.bed", sep="\t", names=["chrom", "start", "end", "label"]
    )
    by_start = dict(zip(keep_df["start"], keep_df["label"]))
    assert by_start == {0: "fold0", 1000: "fold0,fold1", 2000: "free", 3000: "free"}


def test_query_bed_without_and_with_chrom_aliases(tmp_path):
    """--query_bed filters paralog leaks both without and with chromosome alias files."""
    target_bed = tmp_path / "target.bed"
    target_bed.write_text("chr1\t0\t1000\tfold0\nchr1\t2000\t3000\tfold1\n")
    query_bed = tmp_path / "query.bed"
    query_bed.write_text(
        "q1\t0\t1000\tfold0\n"  # matches fold0 only -> kept
        "q1\t2000\t3000\tfold0\n"  # matches fold1 -> merged fold0,fold1 -> dropped
        "q1\t4000\t5000\tfold2\n"  # unaligned -> keeps fold2
    )
    dummy_fasta = _write_chrom_sizes(tmp_path / "dummy.sizes", [("q1", 6000)])

    # 1. Without --q_chrom_alias
    gff_plain = tmp_path / "plain.gff3"
    gff_plain.write_text(
        _gff_line("chr1", 100, 900, "q1", 100, 900, num_ident=640)
        + _gff_line("chr1", 2100, 2900, "q1", 2100, 2900, num_ident=640)
    )
    out_plain = tmp_path / "out_plain"
    hound_data_filter.main(
        [
            "-a",
            "hg38",
            "-o",
            str(out_plain),
            "-l",
            "1000",
            "--query_bed",
            str(query_bed),
            "--keep_free",
            "--min_aln",
            "200",
            "--t_olap_min",
            "200",
            "--q_olap_min",
            "200",
            "--shared_olap_min",
            "200",
            str(gff_plain),
            str(target_bed),
            str(dummy_fasta),
        ]
    )
    df_plain = pd.read_csv(
        out_plain / "hg38" / "sequences.bed",
        sep="\t",
        names=["chrom", "start", "end", "label"],
    )
    assert df_plain.to_dict("records") == [
        {"chrom": "q1", "start": 0, "end": 1000, "label": "fold0"},
        {"chrom": "q1", "start": 4000, "end": 5000, "label": "fold2"},
    ]

    # 2. With --chrom_alias and --q_chrom_alias
    t_alias = tmp_path / "t_alias.tsv"
    t_alias.write_text("chr1\tNC_T1\n")
    q_alias = tmp_path / "q_alias.tsv"
    q_alias.write_text("q1\tNC_Q1\n")
    gff_aliased = tmp_path / "aliased.gff3"
    gff_aliased.write_text(
        _gff_line("NC_T1", 100, 900, "NC_Q1", 100, 900, num_ident=640)
        + _gff_line("NC_T1", 2100, 2900, "NC_Q1", 2100, 2900, num_ident=640)
    )
    out_alias = tmp_path / "out_alias"
    hound_data_filter.main(
        [
            "-a",
            "mm10",
            "-o",
            str(out_alias),
            "-l",
            "1000",
            "--query_bed",
            str(query_bed),
            "--chrom_alias",
            str(t_alias),
            "--q_chrom_alias",
            str(q_alias),
            "--keep_free",
            "--min_aln",
            "200",
            "--t_olap_min",
            "200",
            "--q_olap_min",
            "200",
            "--shared_olap_min",
            "200",
            str(gff_aliased),
            str(target_bed),
            str(dummy_fasta),
        ]
    )
    df_alias = pd.read_csv(
        out_alias / "mm10" / "sequences.bed",
        sep="\t",
        names=["chrom", "start", "end", "label"],
    )
    assert df_alias.to_dict("records") == [
        {"chrom": "q1", "start": 0, "end": 1000, "label": "fold0"},
        {"chrom": "q1", "start": 4000, "end": 5000, "label": "fold2"},
    ]


def test_non_fold_labels_and_comment_only_gzip_gff(tmp_path):
    """Handles train/valid/test labels and comment-only gzipped GFF3."""
    query_sizes = _write_chrom_sizes(tmp_path / "q.sizes", [("q1", 3000)])
    target_bed = tmp_path / "target.bed"
    target_bed.write_text("t1\t0\t1000\ttrain\nt1\t1000\t2000\tvalid\n")

    # 1. train/valid split labels
    gff_tv = tmp_path / "tv.gff3"
    gff_tv.write_text(
        _gff_line("t1", 100, 900, "q1", 100, 900, num_ident=640)
        + _gff_line("t1", 1100, 1900, "q1", 1100, 1900, num_ident=640)
    )
    out_tv = tmp_path / "out_tv"
    hound_data_filter.main(
        [
            "-l",
            "1000",
            "--stride",
            "1000",
            "--tel",
            "0",
            "--min_aln",
            "200",
            "--t_olap_min",
            "200",
            "--q_olap_min",
            "200",
            "--shared_olap_min",
            "200",
            "-o",
            str(out_tv),
            str(gff_tv),
            str(target_bed),
            str(query_sizes),
        ]
    )
    tv_df = pd.read_csv(
        out_tv / "sequences.bed", sep="\t", names=["chrom", "start", "end", "label"]
    )
    assert tv_df["label"].tolist() == ["train", "valid"]

    # 2. Comment-only .gff3.gz
    gff_empty = tmp_path / "empty.gff3.gz"
    with gzip.open(gff_empty, "wt") as f:
        f.write("##gff-version 3\n# comment only\n")
    out_empty = tmp_path / "out_empty"
    hound_data_filter.main(
        [
            "-l",
            "1000",
            "--stride",
            "1000",
            "--tel",
            "0",
            "--keep_free",
            "-o",
            str(out_empty),
            str(gff_empty),
            str(target_bed),
            str(query_sizes),
        ]
    )
    empty_df = pd.read_csv(
        out_empty / "sequences.bed", sep="\t", names=["chrom", "start", "end", "label"]
    )
    assert len(empty_df) == 2
    assert set(empty_df["label"]) == {"free"}
    assert (out_empty / "overlap_nonfree.png").is_file()


def test_break_large_alignments_sense_and_antisense(tmp_path):
    """--break_aln splits large sense (+) and antisense (-) gapped alignments."""
    # Sense alignment: M400 D100 M400 I50 M400 -> target span 1300, query span 1250
    row_sense = {
        "chrom_t": "t1",
        "start_t": 100,
        "end_t": 1399,
        "chrom_q": "q1",
        "start_q": 200,
        "end_q": 1449,
        "strand": "+",
        "gap_str": "M400 D100 M400 I50 M400",
        "pct_identity_gap": 80.0,
        "pct_identity_ungap": 90.0,
    }
    sense_parts = hound_data_filter._break_large_alignment_sense(
        row_sense, break_align_size=500
    )
    assert len(sense_parts) == 2
    assert sense_parts[0]["start_t"] == 100 and sense_parts[0]["end_t"] == 999
    assert sense_parts[0]["start_q"] == 200 and sense_parts[0]["end_q"] == 999
    assert sense_parts[1]["start_t"] == 1000 and sense_parts[1]["end_t"] == 1399
    assert sense_parts[1]["start_q"] == 1000 and sense_parts[1]["end_q"] == 1449

    # Antisense alignment: query coordinates walk downward from end_q
    row_anti = {
        **row_sense,
        "strand": "-",
    }
    anti_parts = hound_data_filter._break_large_alignment_antisense(
        row_anti, break_align_size=500
    )
    assert len(anti_parts) == 2
    assert anti_parts[0]["start_t"] == 100 and anti_parts[0]["end_t"] == 999
    assert anti_parts[0]["end_q"] == 1449 and anti_parts[0]["start_q"] == 650
    assert anti_parts[1]["start_t"] == 1000 and anti_parts[1]["end_t"] == 1399
    assert anti_parts[1]["end_q"] == 649 and anti_parts[1]["start_q"] == 200

    # Breaking 100..1499 at 400 bp keeps [0, 1000) in fold0 and [1000, 2000) in fold1.
    query_sizes = _write_chrom_sizes(tmp_path / "q.sizes", [("q1", 4000)])
    target_bed = tmp_path / "target.bed"
    target_bed.write_text("t1\t0\t1000\tfold0\nt1\t1000\t2000\tfold1\n")
    gff = tmp_path / "break.gff3"
    gff.write_text(
        _gff_line(
            "t1",
            100,
            1499,
            "q1",
            100,
            1499,
            strand="+",
            num_ident=1120,
            gap="M400 M400 M400 M200",
        )
    )
    out_dir = tmp_path / "out_break"
    hound_data_filter.main(
        [
            "-l",
            "1000",
            "--stride",
            "1000",
            "--tel",
            "0",
            "--break_aln",
            "400",
            "--min_aln",
            "200",
            "--t_olap_min",
            "200",
            "--q_olap_min",
            "200",
            "--shared_olap_min",
            "200",
            "-o",
            str(out_dir),
            str(gff),
            str(target_bed),
            str(query_sizes),
        ]
    )
    df = pd.read_csv(
        out_dir / "sequences.bed", sep="\t", names=["chrom", "start", "end", "label"]
    )
    assert set(zip(df["start"], df["label"])) == {(0, "fold0"), (1000, "fold1")}


@needs_bedtools
def test_mappability_filtering_writes_unmap_npy(tmp_path):
    """-u/--umap_t filters unmappable windows and writes aligned mseqs_unmap.npy."""
    query_sizes = _write_chrom_sizes(tmp_path / "q.sizes", [("q1", 3000)])
    target_bed = tmp_path / "target.bed"
    target_bed.write_text("t1\t0\t1000\tfold0\nt1\t1000\t2000\tfold1\n")
    gff = tmp_path / "align.gff3"
    gff.write_text(
        _gff_line("t1", 100, 900, "q1", 100, 900, num_ident=640)
        + _gff_line("t1", 1100, 1900, "q1", 1100, 1900, num_ident=640)
    )
    umap_bed = tmp_path / "umap.bed"
    # Mask 80% of [1000, 2000) so fold1 window is filtered out at umap_t=0.5
    umap_bed.write_text("q1\t1000\t1800\n")

    out_dir = tmp_path / "out_umap"
    hound_data_filter.main(
        [
            "-l",
            "1000",
            "--stride",
            "1000",
            "--tel",
            "0",
            "-w",
            "10",
            "-u",
            str(umap_bed),
            "--umap_t",
            "0.5",
            "--min_aln",
            "200",
            "--t_olap_min",
            "200",
            "--q_olap_min",
            "200",
            "--shared_olap_min",
            "200",
            "-o",
            str(out_dir),
            str(gff),
            str(target_bed),
            str(query_sizes),
        ]
    )
    df = pd.read_csv(
        out_dir / "sequences.bed", sep="\t", names=["chrom", "start", "end", "label"]
    )
    assert df.to_dict("records") == [
        {"chrom": "q1", "start": 0, "end": 1000, "label": "fold0"}
    ]
    unmap = np.load(out_dir / "mseqs_unmap.npy")
    assert unmap.shape == (1, 100)
    assert not unmap.any()
