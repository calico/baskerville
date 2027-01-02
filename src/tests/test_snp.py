import json
import os
import pathlib
import tempfile
import pytest

import argparse

import h5py
import numpy as np
import pandas as pd
import torch

from baskerville.scripts import hound_snp
from baskerville.scripts.hound_snp_folds import build_snp_cmd
from baskerville import dna
from baskerville import snps
from baskerville.snps import (
    compute_scores_cov,
    parse_mix_dtype,
    partition_snp_stats,
    realign_preds,
    stitch_preds,
    frame_gene_masks,
    SNPCluster,
)


@pytest.fixture
def test_vcf_file():
    """Use the fixed test VCF file with known SNPs and correct reference alleles."""
    test_dir = str(pathlib.Path(__file__).parent)
    vcf_file = f"{test_dir}/data/sc3_snps.vcf"

    # Verify the file exists
    assert os.path.exists(vcf_file), f"Test VCF file not found: {vcf_file}"

    return vcf_file


def test_snp_basic(static_model_dir, test_vcf_file):
    """Test basic hound_snp functionality and output format."""
    test_dir = str(pathlib.Path(__file__).parent)
    params_file = f"{test_dir}/data/params_sc3.json"
    model_file = f"{static_model_dir}/sc3_model.pth"
    fasta_file = f"{test_dir}/data/sc3.fa.gz"
    targets_file = f"{test_dir}/data/targets_sc3_me.txt"

    # Create temporary output directory
    with tempfile.TemporaryDirectory() as temp_dir:
        cmd = [
            "-f",
            fasta_file,
            "-t",
            targets_file,
            "-o",
            temp_dir,
            "--stats",
            "logSUM,logD2",
            "--rc",
            "--shifts",
            "0,1",
            params_file,
            model_file,
            test_vcf_file,
        ]

        hound_snp.main(cmd)

        # Check output files exist
        scores_file = f"{temp_dir}/scores.h5"
        assert os.path.exists(scores_file), "scores.h5 file not created"

        # Verify HDF5 file structure and output format
        with h5py.File(scores_file, "r") as h5f:
            # Check required datasets
            assert "snp" in h5f, "Missing 'snp' dataset"
            assert "chr" in h5f, "Missing 'chr' dataset"
            assert "pos" in h5f, "Missing 'pos' dataset"
            assert "ref_allele" in h5f, "Missing 'ref_allele' dataset"
            assert "alt_allele" in h5f, "Missing 'alt_allele' dataset"

            # Check statistics datasets (stored under cov/ prefix)
            for stat in ["logSUM", "logD2"]:
                assert f"cov/{stat}" in h5f, f"Missing 'cov/{stat}' dataset"

            # Check quantile datasets
            for stat in ["logSUM", "logD2"]:
                quantiles_key = f"cov/{stat}_quantiles"
                assert quantiles_key in h5f, f"Missing '{quantiles_key}' dataset"

            # Check that quantiles array exists
            assert "quantiles" in h5f, "Missing 'quantiles' dataset"

            # Check target information - should be copied as separate file
            targets_file_path = os.path.join(temp_dir, "targets_cov.txt")
            assert os.path.exists(targets_file_path), (
                "Missing targets_cov.txt file in output directory"
            )

            targets_df = pd.read_csv(targets_file_path, sep="\t", index_col=0)
            assert len(targets_df) == 2, "Expected 2 targets (from targets_sc3_me.txt)"

            # Check data consistency
            num_snps = len(h5f["snp"])
            assert num_snps == 4, f"Expected 4 SNPs (from sc3_snps.vcf), got {num_snps}"

            # Check shapes
            assert h5f["cov/logSUM"].shape[0] == num_snps, "cov/logSUM shape mismatch"
            assert h5f["cov/logSUM"].shape[1] == 2, (
                "Expected 2 targets (from targets_sc3_me.txt)"
            )

            # Verify data types and ranges
            for stat in ["logSUM", "logD2"]:
                scores = h5f[f"cov/{stat}"][:]
                assert scores.dtype == np.float16, f"cov/{stat} should be float16"
                assert not np.any(np.isnan(scores)), f"cov/{stat} contains NaN values"
                assert np.all(np.isfinite(scores)), (
                    f"cov/{stat} contains infinite values"
                )
                assert scores.var() > 0, f"cov/{stat} should have variance > 0"
                if stat == "logD2":
                    assert np.all(scores >= 0), f"cov/{stat} should be non-negative"


def test_snp_index_range(static_model_dir, test_vcf_file):
    """Test hound_snp with SNP index range."""
    test_dir = str(pathlib.Path(__file__).parent)
    params_file = f"{test_dir}/data/params_sc3.json"
    model_file = f"{static_model_dir}/sc3_model.pth"
    fasta_file = f"{test_dir}/data/sc3.fa.gz"
    targets_file = f"{test_dir}/data/targets_sc3_me.txt"

    with tempfile.TemporaryDirectory() as temp_dir:
        cmd = [
            "-f",
            fasta_file,
            "-o",
            temp_dir,
            "--index_start",
            "0",
            "--index_end",
            "3",
            "-t",
            targets_file,
            params_file,
            model_file,
            test_vcf_file,
        ]

        hound_snp.main(cmd)

        # Check output
        scores_file = f"{temp_dir}/scores.h5"
        assert os.path.exists(scores_file)

        with h5py.File(scores_file, "r") as h5f:
            num_snps = len(h5f["snp"])
            assert num_snps == 3, (
                f"Expected 3 SNPs (from index range 0-3), got {num_snps}"
            )


def test_snp_cluster_snps(static_model_dir, test_vcf_file):
    """Test hound_snp with SNP clustering."""
    test_dir = str(pathlib.Path(__file__).parent)
    params_file = f"{test_dir}/data/params_sc3.json"
    model_file = f"{static_model_dir}/sc3_model.pth"
    fasta_file = f"{test_dir}/data/sc3.fa.gz"
    targets_file = f"{test_dir}/data/targets_sc3_me.txt"

    with tempfile.TemporaryDirectory() as temp_dir:
        cmd = [
            "-f",
            fasta_file,
            "-o",
            temp_dir,
            "-c",
            "0.25",  # Cluster SNPs within 25% of seq length
            "-t",
            targets_file,
            params_file,
            model_file,
            test_vcf_file,
        ]

        hound_snp.main(cmd)

        scores_file = f"{temp_dir}/scores.h5"
        assert os.path.exists(scores_file)


@pytest.mark.parametrize("center_gene", [False, True])
def test_snp_gene_scoring(static_model_dir, test_vcf_file, center_gene):
    """Test hound_snp with gene-specific scoring."""
    test_dir = str(pathlib.Path(__file__).parent)
    params_file = f"{test_dir}/data/params_sc3.json"
    model_file = f"{static_model_dir}/sc3_model.pth"
    fasta_file = f"{test_dir}/data/sc3.fa.gz"
    targets_file = f"{test_dir}/data/targets_sc3_me.txt"
    gtf_file = f"{test_dir}/data/sc3_genes.gtf"

    with tempfile.TemporaryDirectory() as temp_dir:
        cmd = [
            "-f",
            fasta_file,
            "-t",
            targets_file,
            "-o",
            temp_dir,
            "-g",  # Option for gene annotations
            gtf_file,
            "--stats",
            "logSUM,covgene/logSUM,covgene/logD2",
            "--rc",
            params_file,
            model_file,
            test_vcf_file,
        ]

        if center_gene:
            cmd.insert(0, "--center_gene")
        hound_snp.main(cmd)

        scores_file = f"{temp_dir}/scores.h5"
        assert os.path.exists(scores_file)

        with h5py.File(scores_file, "r") as h5f:
            # Check for common SNP datasets
            assert "snp" in h5f
            assert "chr" in h5f
            assert "pos" in h5f
            num_snps_in_vcf = len(h5f["snp"])

            if center_gene:
                assert "cov/logSUM" not in h5f
            else:
                assert h5f["cov/logSUM"].shape == (num_snps_in_vcf, 2)

            # Check for gene-specific datasets
            assert "gene_ids" in h5f, "Missing 'gene_ids' dataset"
            assert "snp_idx" in h5f, "Missing 'snp_idx' (score mapping)"
            assert "gene_idx" in h5f, "Missing 'gene_idx' (score mapping)"

            num_genes = len(h5f["gene_ids"])
            num_snp_gene_pairs = len(h5f["snp_idx"])
            assert len(h5f["gene_idx"]) == num_snp_gene_pairs

            assert num_genes > 0, (
                f"Should find genes with sc3_snps.vcf, got {num_genes}"
            )
            assert num_snp_gene_pairs > 0, (
                f"Should find SNP-gene overlaps, got {num_snp_gene_pairs}"
            )

            # Verify indices are valid
            assert np.all(h5f["snp_idx"][:] < num_snps_in_vcf), (
                "Invalid snp_idx values (out of bounds)"
            )
            assert np.all(h5f["snp_idx"][:] >= 0), "Invalid snp_idx values (negative)"
            assert np.all(h5f["gene_idx"][:] < num_genes), (
                "Invalid gene_idx values (out of bounds)"
            )
            assert np.all(h5f["gene_idx"][:] >= 0), "Invalid gene_idx values (negative)"

            # Check gene-sliced coverage score datasets (covgene/ prefix)
            for stat in ["covgene/logSUM", "covgene/logD2"]:
                assert stat in h5f, f"Missing '{stat}' dataset"
                scores = h5f[stat][:]
                assert scores.shape[1] == 2, (
                    f"Expected 2 targets for {stat}, got {scores.shape[1]}"
                )
                assert scores.dtype == np.float16, f"{stat} should be float16"

                if num_snp_gene_pairs > 0:
                    assert scores.shape[0] == num_snp_gene_pairs, (
                        f"{stat} shape mismatch with snp_idx/gene_idx length"
                    )
                    assert not np.any(np.isnan(scores)), f"{stat} contains NaN values"
                    assert np.all(np.isfinite(scores)), (
                        f"{stat} contains infinite values"
                    )
                    if num_snp_gene_pairs > 1 and scores.shape[1] > 0:
                        assert scores.var() > 0, (
                            f"{stat} should have variance > 0 (pairs: {num_snp_gene_pairs})"
                        )

            # Check target information - should be copied as separate file
            targets_file_path = os.path.join(temp_dir, "targets_cov.txt")
            assert os.path.exists(targets_file_path), (
                "Missing targets_cov.txt file in output directory"
            )

            # Read targets file to verify content
            import pandas as pd

            targets_df = pd.read_csv(targets_file_path, sep="\t", index_col=0)
            assert len(targets_df) == 2, "Expected 2 targets (from targets_sc3_me.txt)"


def test_snp_gene_scoring_span(static_model_dir, test_vcf_file):
    """Test hound_snp with gene-specific scoring using --span."""
    test_dir = str(pathlib.Path(__file__).parent)
    params_file = f"{test_dir}/data/params_sc3.json"
    model_file = f"{static_model_dir}/sc3_model.pth"
    fasta_file = f"{test_dir}/data/sc3.fa.gz"
    targets_file = f"{test_dir}/data/targets_sc3_me.txt"
    gtf_file = f"{test_dir}/data/sc3_genes.gtf"

    with tempfile.TemporaryDirectory() as temp_dir:
        cmd = [
            "-f",
            fasta_file,
            "-t",
            targets_file,
            "-o",
            temp_dir,
            "-g",
            gtf_file,
            "--span",
            "--stats",
            "covgene/logSUM",
            params_file,
            model_file,
            test_vcf_file,
        ]

        hound_snp.main(cmd)

        scores_file = f"{temp_dir}/scores.h5"
        assert os.path.exists(scores_file)

        with h5py.File(scores_file, "r") as h5f:
            assert "gene_ids" in h5f
            assert "snp_idx" in h5f
            assert "gene_idx" in h5f
            assert "covgene/logSUM" in h5f
            # Shape sanity: rows == snp_gene pairs, columns == targets
            logsum = h5f["covgene/logSUM"][:]
            assert logsum.ndim == 2
            assert logsum.shape[1] == 2  # 2 targets


@pytest.mark.parametrize("center_gene", [False, True])
def test_snp_covgene_only_gene_tracks(static_model_dir, test_vcf_file, center_gene):
    """covgene/-only runs predict and report gene tracks only."""
    test_dir = str(pathlib.Path(__file__).parent)
    params_file = f"{test_dir}/data/params_sc3.json"
    model_file = f"{static_model_dir}/sc3_model.pth"
    fasta_file = f"{test_dir}/data/sc3.fa.gz"
    gtf_file = f"{test_dir}/data/sc3_genes.gtf"

    with tempfile.TemporaryDirectory() as temp_dir:
        # mark the second track as non-gene
        targets_df = pd.read_csv(
            f"{test_dir}/data/targets_sc3_me.txt", sep="\t", index_col=0
        )
        targets_df.loc[1, "strand_pair"] = 1
        targets_df.loc[1, "gene"] = 0
        targets_file = f"{temp_dir}/targets.txt"
        targets_df.to_csv(targets_file, sep="\t")

        cmd = [
            "-f",
            fasta_file,
            "-t",
            targets_file,
            "-o",
            temp_dir,
            "-g",
            gtf_file,
            "--stats",
            "covgene/logSUM",
            params_file,
            model_file,
            test_vcf_file,
        ]
        if center_gene:
            cmd.append("--center_gene")

        hound_snp.main(cmd)

        with h5py.File(f"{temp_dir}/scores.h5", "r") as h5f:
            assert h5f["covgene/logSUM"].shape[1] == 1
        for name in ["targets_cov.txt", "targets_covgene.txt"]:
            out_df = pd.read_csv(f"{temp_dir}/{name}", sep="\t", index_col=0)
            assert list(out_df.identifier) == ["H3K4ME3_S0"]


def test_snp_covgene_gene_desert(static_model_dir, test_vcf_file, monkeypatch):
    """covgene/-only runs skip clusters without genes and finish with empty outputs."""

    def no_predict(*args):
        raise AssertionError("gene-less cluster was scored")

    monkeypatch.setattr(SNPCluster, "get_1hots", no_predict)
    test_dir = str(pathlib.Path(__file__).parent)
    with tempfile.TemporaryDirectory() as temp_dir:
        gtf_file = f"{temp_dir}/desert.gtf"
        with open(gtf_file, "w") as gtf_out:
            gtf_out.write('chrZ\tSGD\texon\t335\t649\t.\t+\t.\tgene_id "Z1";\n')

        hound_snp.main(
            [
                "-f",
                f"{test_dir}/data/sc3.fa.gz",
                "-t",
                f"{test_dir}/data/targets_sc3_me.txt",
                "-o",
                temp_dir,
                "-g",
                gtf_file,
                "--stats",
                "covgene/logSUM",
                f"{test_dir}/data/params_sc3.json",
                f"{static_model_dir}/sc3_model.pth",
                test_vcf_file,
            ]
        )

        with h5py.File(f"{temp_dir}/scores.h5", "r") as h5f:
            assert h5f["covgene/logSUM"].shape[0] == 0
            assert np.isnan(h5f["covgene/logSUM_quantiles"][:]).all()
            assert h5f["progress_status"][()] == b"completed"


def test_snp_cov_model_gene_scoring(static_model_dir, test_vcf_file):
    """Test coverage-only model with GTF: SNP-indexed logFC + gene-sliced logD2.

    Coverage models have no gene head, so gene/ datasets should NOT be created.
    """
    test_dir = str(pathlib.Path(__file__).parent)
    params_file = f"{test_dir}/data/params_sc3.json"
    model_file = f"{static_model_dir}/sc3_model.pth"
    fasta_file = f"{test_dir}/data/sc3.fa.gz"
    targets_file = f"{test_dir}/data/targets_sc3_me.txt"
    gtf_file = f"{test_dir}/data/sc3_genes.gtf"

    with tempfile.TemporaryDirectory() as temp_dir:
        cmd = [
            "-f",
            fasta_file,
            "-t",
            targets_file,
            "-o",
            temp_dir,
            "-g",
            gtf_file,
            "--stats",
            "logFC,covgene/logD2",
            params_file,
            model_file,
            test_vcf_file,
        ]

        hound_snp.main(cmd)

        with h5py.File(f"{temp_dir}/scores.h5", "r") as h5f:
            num_snps = len(h5f["snp"])

            # SNP-indexed coverage logFC (full-sequence)
            assert "cov/logFC" in h5f, "Missing 'cov/logFC'"
            logfc = h5f["cov/logFC"][:]
            assert logfc.shape == (num_snps, 2)
            assert logfc.dtype == np.float16
            assert not np.any(np.isnan(logfc))

            # gene-sliced logD2 (pair-indexed)
            assert "covgene/logD2" in h5f, "Missing 'covgene/logD2'"
            assert "gene_ids" in h5f
            assert "snp_idx" in h5f
            assert "gene_idx" in h5f
            num_pairs = len(h5f["snp_idx"])
            assert num_pairs > 0
            logd2 = h5f["covgene/logD2"][:]
            assert logd2.shape == (num_pairs, 2)
            assert logd2.dtype == np.float16
            assert not np.any(np.isnan(logd2))

            # no gene head → no gene/ datasets
            all_keys = []
            h5f.visititems(lambda name, obj: all_keys.append(name))
            assert not any(k.startswith("gene/") for k in all_keys)


def test_snp_gene_head_model_scoring(model_gene_dir, test_vcf_file):
    """Test gene head model with GTF: cov/logFC + covgene/logD2 + gene/logFC.

    The gene head model has both coverage and gene heads. gene/logFC stores
    the gene head logFC (explicitly requested, not auto-added).
    """
    test_dir = str(pathlib.Path(__file__).parent)
    params_file = f"{test_dir}/data/params_sc3_gene.json"
    model_file = f"{model_gene_dir}/model_best.pth"
    fasta_file = f"{test_dir}/data/sc3.fa.gz"
    targets_file = f"{test_dir}/data/targets_sc3_me.txt"
    gtf_file = f"{test_dir}/data/sc3_genes.gtf"

    with tempfile.TemporaryDirectory() as temp_dir:
        cmd = [
            "-f",
            fasta_file,
            "-t",
            targets_file,
            "-o",
            temp_dir,
            "-g",
            gtf_file,
            "--stats",
            "logFC,covgene/logD2,gene/logFC",
            params_file,
            model_file,
            test_vcf_file,
        ]

        hound_snp.main(cmd)

        with h5py.File(f"{temp_dir}/scores.h5", "r") as h5f:
            num_snps = len(h5f["snp"])
            num_pairs = len(h5f["snp_idx"])
            assert num_pairs > 0

            # SNP-indexed coverage logFC (full-sequence)
            assert "cov/logFC" in h5f
            logfc_cov = h5f["cov/logFC"][:]
            assert logfc_cov.shape == (num_snps, 2)
            assert logfc_cov.dtype == np.float16

            # gene-sliced coverage logD2
            assert "covgene/logD2" in h5f
            logd2 = h5f["covgene/logD2"][:]
            assert logd2.shape == (num_pairs, 2)

            # gene head logFC (explicitly requested)
            assert "gene/logFC" in h5f
            logfc_gene_head = h5f["gene/logFC"][:]
            assert logfc_gene_head.shape == (num_pairs, 2)  # 2 gene targets
            assert logfc_gene_head.dtype == np.float16
            assert not np.any(np.isnan(logfc_gene_head))


# Test removed - no longer needed since we use fixed sc3_snps.vcf file


def test_snp_normalization(static_model_dir, test_vcf_file):
    """Test hound_snp with normalization file."""
    test_dir = str(pathlib.Path(__file__).parent)
    params_file = f"{test_dir}/data/params_sc3.json"
    model_file = f"{static_model_dir}/sc3_model.pth"
    fasta_file = f"{test_dir}/data/sc3.fa.gz"
    targets_file = f"{test_dir}/data/targets_sc3_me.txt"

    # Create temporary output directory
    with tempfile.TemporaryDirectory() as temp_dir:
        # First, create a normalization file by running without normalization
        norm_dir = f"{temp_dir}/norm"
        os.makedirs(norm_dir)

        cmd_norm = [
            "-f",
            fasta_file,
            "-t",
            targets_file,
            "-o",
            norm_dir,
            "--stats",
            "logSUM,logD2",
            params_file,
            model_file,
            test_vcf_file,
        ]

        hound_snp.main(cmd_norm)

        norm_file = f"{norm_dir}/scores.h5"
        assert os.path.exists(norm_file), "Normalization file not created"

        # Now run with normalization
        test_dir_norm = f"{temp_dir}/with_norm"
        os.makedirs(test_dir_norm)

        cmd = [
            "-f",
            fasta_file,
            "-t",
            targets_file,
            "-o",
            test_dir_norm,
            "-n",
            norm_file,
            "--stats",
            "logSUM,logD2",
            params_file,
            model_file,
            test_vcf_file,
        ]

        hound_snp.main(cmd)

        # Check output files exist
        scores_file = f"{test_dir_norm}/scores.h5"
        assert os.path.exists(scores_file), "scores.h5 file not created"

        # Verify HDF5 file structure
        with h5py.File(scores_file, "r") as h5f:
            # Check required datasets
            assert "snp" in h5f, "Missing 'snp' dataset"
            assert "quantiles" in h5f, "Missing 'quantiles' dataset"

            # Check quantile datasets exist
            for stat in ["logSUM", "logD2"]:
                quantiles_key = f"cov/{stat}_quantiles"
                assert quantiles_key in h5f, f"Missing '{quantiles_key}' dataset"

            # Verify that quantiles were computed (should have same structure as norm file)
            with h5py.File(norm_file, "r") as norm_h5:
                for stat in ["logSUM", "logD2"]:
                    quantiles_key = f"cov/{stat}_quantiles"
                    if quantiles_key in norm_h5:
                        # Quantiles should be the same shape (targets dimension)
                        assert (
                            h5f[quantiles_key].shape[1]
                            == norm_h5[quantiles_key].shape[1]
                        ), f"Quantiles shape mismatch for {stat}"


def test_snp_normalization_missing_file(static_model_dir, test_vcf_file):
    """Test hound_snp with missing normalization file (should fail)."""
    test_dir = str(pathlib.Path(__file__).parent)
    params_file = f"{test_dir}/data/params_sc3.json"
    model_file = f"{static_model_dir}/sc3_model.pth"
    fasta_file = f"{test_dir}/data/sc3.fa.gz"
    targets_file = f"{test_dir}/data/targets_sc3_me.txt"

    with tempfile.TemporaryDirectory() as temp_dir:
        # Use a non-existent normalization file
        missing_norm_file = f"{temp_dir}/missing_norm.h5"

        cmd = [
            "-f",
            fasta_file,
            "-t",
            targets_file,
            "-o",
            temp_dir,
            "-n",
            missing_norm_file,
            "--stats",
            "logSUM",
            params_file,
            model_file,
            test_vcf_file,
        ]

        with pytest.raises(FileNotFoundError, match="not found"):
            hound_snp.main(cmd)


def test_vcf_fixture_validity(test_vcf_file):
    """Test that the test VCF file is valid and contains expected SNPs."""
    # VCF file should exist
    assert os.path.exists(test_vcf_file)

    # Verify it's a valid VCF format
    with open(test_vcf_file, "r") as f:
        content = f.read()
        assert "##fileformat=VCFv4.2" in content
        assert "#CHROM" in content

    # Check that we have the expected number of variants
    lines = content.strip().split("\n")
    variant_lines = [line for line in lines if not line.startswith("#")]
    assert len(variant_lines) == 4, (
        f"Expected 4 variants in sc3_snps.vcf, got {len(variant_lines)}"
    )

    # Verify specific SNPs are present
    expected_positions = [1000, 2000, 3000, 4000]
    positions_found = []
    for line in variant_lines:
        fields = line.split("\t")
        assert fields[0] == "chrI", f"Expected chromosome chrI, got {fields[0]}"
        positions_found.append(int(fields[1]))

    assert positions_found == expected_positions, (
        f"Expected positions {expected_positions}, got {positions_found}"
    )


@pytest.mark.parametrize(
    "stats,expected",
    [
        ([], ([], [], [])),
        (
            ["logFC", "cov/logD2", "gene/logFC", "covgene/nD1", "logFC"],
            (["cov/logFC", "cov/logD2", "cov/logFC"], ["covgene/nD1"], ["gene/logFC"]),
        ),
        (
            ["other/name", "covgene/logSUM", "gene/logFC", "covgene/nD1"],
            (["cov/other/name"], ["covgene/logSUM", "covgene/nD1"], ["gene/logFC"]),
        ),
    ],
)
def test_partition_snp_stats(stats, expected):
    original = stats.copy()
    assert partition_snp_stats(stats) == expected
    assert stats == original


def test_parse_mix_dtype_warns_below_float32(capsys):
    assert parse_mix_dtype("float32") is torch.float32
    assert "WARNING" not in capsys.readouterr().err
    assert parse_mix_dtype("bfloat16") is torch.bfloat16
    assert "WARNING" in capsys.readouterr().err


def test_snp_folds_passes_mix_dtype():
    args = argparse.Namespace(
        mix_dtype="bfloat16", params_file="p.json", vcf_file="v.vcf"
    )
    assert "-m bfloat16" in build_snp_cmd(args, "m.pth", 0, 1)
    args.mix_dtype = "float32"
    assert "-m" not in build_snp_cmd(args, "m.pth", 0, 1).split()


def test_snp_folds_passes_compile():
    args = argparse.Namespace(compile=True, params_file="p.json", vcf_file="v.vcf")
    assert "--compile" in build_snp_cmd(args, "m.pth", 0, 1).split()


def test_snp_folds_passes_allow_tf32():
    args = argparse.Namespace(
        mix_dtype="float32", allow_tf32=True, params_file="p.json", vcf_file="v.vcf"
    )
    assert "--allow_tf32" in build_snp_cmd(args, "m.pth", 0, 1).split()
    args.allow_tf32 = False
    assert "--allow_tf32" not in build_snp_cmd(args, "m.pth", 0, 1).split()
    args.allow_tf32 = True
    args.mix_dtype = "bfloat16"
    assert "--allow_tf32" not in build_snp_cmd(args, "m.pth", 0, 1).split()


@pytest.mark.parametrize(
    "extra_flags,expected",
    [
        ([], [True]),
        (["--allow_tf32"], [False]),
        (["-m", "bfloat16"], []),
    ],
)
def test_snp_cli_configures_float32_precision(
    static_model_dir, test_vcf_file, monkeypatch, tmp_path, extra_flags, expected
):
    """hound_snp enforces strict IEEE under float32 unless --allow_tf32 is passed."""
    test_dir = str(pathlib.Path(__file__).parent)
    calls = []
    monkeypatch.setattr(
        snps,
        "configure_float32_precision",
        lambda *, strict_ieee: calls.append(strict_ieee),
    )
    hound_snp.main(
        [
            "-f",
            f"{test_dir}/data/sc3.fa.gz",
            "-t",
            f"{test_dir}/data/targets_sc3_me.txt",
            "-o",
            str(tmp_path),
            "--stats",
            "logSUM",
            *extra_flags,
            f"{test_dir}/data/params_sc3.json",
            f"{static_model_dir}/sc3_model.pth",
            test_vcf_file,
        ]
    )
    assert calls == expected


def test_snp_warns_for_hydra3_under_float32(
    static_model_dir, test_vcf_file, monkeypatch, tmp_path, capsys
):
    """Scoring a Hydra3 model with --mix_dtype float32 emits a stderr warning."""
    from baskerville.layers import Hydra3
    from baskerville import seqnn

    class _DummyHydra3(Hydra3):
        def __init__(self):
            torch.nn.Module.__init__(self)

    orig_init = seqnn.SeqNN.__init__

    def _init_with_hydra3(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.model._dummy_hydra3 = _DummyHydra3()

    monkeypatch.setattr(
        snps, "configure_float32_precision", lambda *, strict_ieee: None
    )
    monkeypatch.setattr(seqnn.SeqNN, "__init__", _init_with_hydra3)
    test_dir = str(pathlib.Path(__file__).parent)
    hound_snp.main(
        [
            "-f",
            f"{test_dir}/data/sc3.fa.gz",
            "-t",
            f"{test_dir}/data/targets_sc3_me.txt",
            "-o",
            str(tmp_path),
            "--stats",
            "logSUM",
            f"{test_dir}/data/params_sc3.json",
            f"{static_model_dir}/sc3_model.pth",
            test_vcf_file,
        ]
    )
    err = capsys.readouterr().err
    assert "Hydra3" in err
    assert "bfloat16" in err


def test_snp_mix_dtype_takes_effect(static_model_dir, test_vcf_file, capsys):
    """-m bfloat16 must change the model's precision (it was once a silent no-op)."""
    test_dir = str(pathlib.Path(__file__).parent)
    scores = {}
    with tempfile.TemporaryDirectory() as temp_dir:
        for mix_dtype in ["float32", "bfloat16"]:
            out_dir = f"{temp_dir}/{mix_dtype}"
            cmd = [
                "-f",
                f"{test_dir}/data/sc3.fa.gz",
                "-t",
                f"{test_dir}/data/targets_sc3_me.txt",
                "-o",
                out_dir,
                "--stats",
                "logSUM",
                "-m",
                mix_dtype,
                f"{test_dir}/data/params_sc3.json",
                f"{static_model_dir}/sc3_model.pth",
                test_vcf_file,
            ]
            hound_snp.main(cmd)
            warned = "WARNING: --mix_dtype" in capsys.readouterr().err
            assert warned == (mix_dtype != "float32")
            with h5py.File(f"{out_dir}/scores.h5", "r") as h5:
                scores[mix_dtype] = h5["cov/logSUM"][:]
    assert not np.array_equal(scores["float32"], scores["bfloat16"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compile targets GPU")
def test_snp_compile_matches_eager(static_model_dir, test_vcf_file):
    """--compile runs and reproduces eager scores up to fusion reassociation."""
    test_dir = str(pathlib.Path(__file__).parent)
    scores = {}
    with tempfile.TemporaryDirectory() as temp_dir:
        for compile_flag in [[], ["--compile"]]:
            out_dir = f"{temp_dir}/{len(compile_flag)}"
            cmd = [
                "-f",
                f"{test_dir}/data/sc3.fa.gz",
                "-t",
                f"{test_dir}/data/targets_sc3_me.txt",
                "-o",
                out_dir,
                "--stats",
                "logSUM",
                "--rc",
                *compile_flag,
                f"{test_dir}/data/params_sc3.json",
                f"{static_model_dir}/sc3_model.pth",
                test_vcf_file,
            ]
            hound_snp.main(cmd)
            with h5py.File(f"{out_dir}/scores.h5", "r") as h5:
                scores[len(compile_flag)] = h5["cov/logSUM"][:].astype("float32")
    np.testing.assert_allclose(scores[1], scores[0], rtol=1e-2, atol=1e-2)


def test_stitch_indel_coordinates():
    """Stitching the longer allele aligns every position with the shorter allele."""
    L, p, k = 64, 30, 3  # length, anchor index, indel size
    ref = torch.arange(L, dtype=torch.float32).reshape(1, 1, L)
    alt_del = torch.cat(
        (ref[..., : p + 1], ref[..., p + 1 + k :], -ref[..., :k] - 1), -1
    )

    def predict(x, shift):  # identity model: predictions are coordinate labels
        return dna.torch_shift(x, shift, null_value=-1).squeeze(0)

    # deletion: stitch the reference, compare to the unshifted alternate
    ref_st = stitch_preds([predict(ref, 0)], [predict(ref, -k)], p + 1)[0]
    assert torch.equal(ref_st[:, : L - k], predict(alt_del, 0)[:, : L - k])

    # insertion: stitch the alternate, compare to the reference
    alt_ins = torch.cat(
        (ref[..., : p + 1], torch.full((1, 1, k), 99.0), ref[..., p + 1 : L - k]), -1
    )
    alt_st = stitch_preds([predict(alt_ins, 0)], [predict(alt_ins, -k)], p + 1)[0]
    assert torch.equal(alt_st[:, : L - k], predict(ref, 0)[:, : L - k])


@pytest.mark.parametrize(
    "pos,indel_bins,expected",
    [
        (-1, 1, [101, 102, 103, 104, 105, 106, 107, 7]),
        (-1, -1, [0, 100, 101, 102, 103, 104, 105, 106]),
        (-2, 1, [101, 102, 103, 104, 105, 106, 107, 7]),
        (-2, -1, [0, 100, 101, 102, 103, 104, 105, 106]),
        (3, 1, [100, 101, 102, 104, 105, 106, 107, 7]),
        (3, -1, [100, 101, 102, 3, 103, 104, 105, 106]),
        (8, 1, [100, 101, 102, 103, 104, 105, 106, 107]),
        (8, -1, [100, 101, 102, 103, 104, 105, 106, 107]),
        (9, 1, [100, 101, 102, 103, 104, 105, 106, 107]),
        (9, -1, [100, 101, 102, 103, 104, 105, 106, 107]),
        (-1, 10, [0, 1, 2, 3, 4, 5, 6, 7]),
        (-1, -10, [0, 1, 2, 3, 4, 5, 6, 7]),
        (3, 10, [100, 101, 102, 3, 4, 5, 6, 7]),
        (3, -10, [100, 101, 102, 3, 4, 5, 6, 7]),
    ],
)
def test_realign_preds_boundaries(pos, indel_bins, expected):
    ref = torch.arange(8, dtype=torch.float32).reshape(1, 8)
    alt = ref + 100
    aligned = realign_preds([ref], [alt], pos, indel_bins * 32, 32)[0]
    torch.testing.assert_close(aligned, torch.tensor([expected], dtype=ref.dtype))


@pytest.mark.parametrize(
    "pos,expected",
    [
        (-2, [100, 101, 102, 103, 104, 105, 106, 107]),
        (-1, [100, 101, 102, 103, 104, 105, 106, 107]),
        (0, [100, 101, 102, 103, 104, 105, 106, 107]),
        (3, [0, 1, 2, 103, 104, 105, 106, 107]),
        (8, [0, 1, 2, 3, 4, 5, 6, 7]),
        (9, [0, 1, 2, 3, 4, 5, 6, 7]),
    ],
)
def test_stitch_preds_boundaries(pos, expected):
    """A variant upstream of the output window takes every bin from the right prediction."""
    left = torch.arange(8, dtype=torch.float32).reshape(1, 8)
    stitched = stitch_preds([left], [left + 100], pos)[0]
    torch.testing.assert_close(stitched, torch.tensor([expected], dtype=left.dtype))


@pytest.mark.parametrize("indel_nt", [64, -64, 48, -48, 16, -16, 10, -10])
def test_predict_variant_realigns_without_stitch(indel_nt):
    """Without stitch, predict_variant realigns the alternate by whole bins, rounding ties
    down; indels of at most half a bin, and calls without output_stride, leave it unchanged."""
    from types import SimpleNamespace
    from baskerville.snps import predict_variant

    L, p, stride = 16, 5, 32
    ref = torch.arange(L, dtype=torch.float32).reshape(1, L)  # bin labels
    k = {64: 2, 48: 1, 16: 0, 10: 0}[abs(indel_nt)]
    if (
        indel_nt > 0
    ):  # inserted bins (-1) after the variant bin; reference pushed off the edge
        alt = torch.cat(
            (ref[:, :p], torch.full((1, k), -1.0), ref[:, p : L - k]), dim=1
        )
    else:  # deleted bins removed; padding (-9) at the edge
        alt = torch.cat((ref[:, :p], ref[:, p + k :], torch.full((1, k), -9.0)), dim=1)
    snp = SimpleNamespace(indel_size=lambda: indel_nt, pos=0, flipped=False)

    def predict(x, shifts, indel_size=0, var_pos=0):
        return [x], []

    _, ap, _, _, _ = predict_variant(
        predict, None, alt, [ref], [], snp, p, [0], False, output_stride=stride
    )
    torch.testing.assert_close(ap[0], ref if k else alt)
    _, ap, _, _, _ = predict_variant(predict, None, alt, [ref], [], snp, p, [0], False)
    torch.testing.assert_close(ap[0], alt)


def test_stack_shifts_views_single_shift():
    """One shift comes back as a view of the cached prediction (no copy); several are stacked."""
    from baskerville.snps import stack_shifts

    a, b = torch.rand(3, 8), torch.rand(3, 8)
    one = stack_shifts([a])
    assert one.shape == (1, 3, 8) and one.data_ptr() == a.data_ptr()
    torch.testing.assert_close(stack_shifts([a, b]), torch.stack([a, b]))


def test_frame_gene_masks():
    """Gene masks follow exons into shifted and alternate allele coordinates."""
    from types import SimpleNamespace
    from baskerville.gene import Gene

    gene = Gene("chr1", "+", {})
    gene.add_exon(32, 64)  # upstream of the variant at 80 (bin 2): bin 1
    gene.add_exon(64, 96)  # spans the variant
    gene.add_exon(320, 352)  # downstream: bin 10 in the reference
    gsc = SimpleNamespace(genes=[gene], pstart=0, pend=640)

    def bins(shift, indel_size):
        gom, gp = frame_gene_masks(gsc, 32, 20, "cpu", False, shift, indel_size, 80)
        assert gp.item()
        return torch.nonzero(gom[0, 0]).flatten().tolist()

    assert bins(0, 0) == [1, 2, 10]
    assert bins(0, -64) == [
        1,
        2,
        8,
    ]  # 64 nt deletion removes the spanning exon's 3' part
    assert bins(0, 64) == [1, 2, 4, 12]  # 64 nt insertion splits the spanning exon
    assert bins(-64, 0) == [0, 8]  # reference shifted left; first exon leaves window


@pytest.mark.parametrize("ref_allele,alt_allele", [("A", "ATTT"), ("ATTT", "A")])
def test_stitch_flanked_inputs_have_no_padding(ref_allele, alt_allele):
    """With alleles built on a seq_flank window, every model input is real sequence,
    and the shifted longer allele is the right-matched sequence."""
    from types import SimpleNamespace
    from baskerville import dna
    from baskerville.snps import predict_allele, predict_variant, seq_flank
    from baskerville.vcf import make_alt_1hot

    L, p, shifts = 12, 6, [-1, 0, 1]
    snp = SimpleNamespace(
        indel_size=lambda: len(alt_allele) - len(ref_allele), pos=0, flipped=False
    )
    m = seq_flank(SimpleNamespace(snps=[snp]), shifts)
    seq = "".join(np.random.default_rng(0).choice(list("ACGT"), L + 2 * m))
    seq = seq[: m + p] + ref_allele + seq[m + p + len(ref_allele) :]
    ref_np = dna.dna_1hot(seq)
    alt_np = make_alt_1hot(ref_np, m + p, ref_allele, alt_allele)
    ref, alt = (torch.tensor(x.T[None], dtype=torch.float32) for x in (ref_np, alt_np))
    inputs = []

    class Model:  # records its inputs and returns them as coverage
        seq_length = L

        def __call__(self, x, head, gene_out_mask=None, gene_presence=None):
            inputs.append(x)
            return SimpleNamespace(coverage=x, has_gene=False)

        def untransform_fn(self, x, targets_df):
            return x

    def predict(x, shifts, indel_size=0, var_pos=0):
        return predict_allele(Model(), x, shifts, None, None)

    ref_cov, _ = predict(ref, shifts)
    predict_variant(predict, ref, alt, ref_cov, [], snp, p, shifts, True)
    k = abs(snp.indel_size())
    longer = alt if snp.indel_size() > 0 else ref
    expected = [ref[..., m - s : m - s + L] for s in shifts]
    expected += [alt[..., m - s : m - s + L] for s in shifts]
    expected += [longer[..., m - s + k : m - s + k + L] for s in shifts]
    assert len(inputs) == len(expected)
    for x, e in zip(inputs, expected):
        assert ((x == 0) | (x == 1)).all() and (x.sum(1) == 1).all()  # no N
        torch.testing.assert_close(x, e)


def test_refalt_track_swap_keeps_original_labels(tmp_path):
    from baskerville.snps import write_refalt_targets

    targets = pd.DataFrame(
        {"identifier": ["a+", "a-", "b+", "b-"], "strand_pair": [5, 2, 9, 7]},
        index=[2, 5, 7, 9],
    )
    first = write_refalt_targets(targets, ["a+"], tmp_path)
    second = write_refalt_targets(targets, ["b+"], tmp_path)
    assert first.parent != second.parent
    assert write_refalt_targets(targets, ["a-"], tmp_path) == first
    for path, indices in [(first, [2, 5]), (second, [7, 9])]:
        pd.testing.assert_frame_equal(
            pd.read_csv(path, sep="\t", index_col=0), targets.loc[indices]
        )


def test_logdinf_is_max_unnormalized_log_difference():
    from baskerville import dataset

    torch.manual_seed(0)
    ref = torch.rand(2, 4, 16) * 5  # shifts x tracks x bins
    alt = ref.clone()
    alt[:, 0, 1] += 3.0  # outside local window [6, 10)
    alt[:, 1, 7] += 4.0  # inside local window
    alt[:, 2, 12] += 2.0  # minus strand of (-, +) pair
    alt[:, 3, 5] += 1.5  # plus strand of (-, +) pair

    targets = pd.DataFrame(
        {
            "identifier": ["u0", "u1", "pair-", "pair+"],
            "strand_pair": [0, 1, 3, 2],
        }
    )
    st = dataset.make_strand_transform(targets, dataset.targets_prep_strand(targets))
    local_mask = np.array([True, False, False, False])
    scores = compute_scores_cov(
        ref,
        alt,
        ["covgene/logDinf", "logD2"],
        strand_transform=st,
        local_mask=local_mask,
        snp_seq_bin=8,
        window_bins=4,
    )
    log_diff = torch.log2(alt + 1) - torch.log2(ref + 1)
    per_track = log_diff.abs().amax(dim=2).mean(dim=0).numpy()
    per_track[0] = log_diff[:, 0, 6:10].abs().amax(dim=1).mean(dim=0).item()
    want = np.array([per_track[0], per_track[1], per_track[2] + per_track[3]])
    assert set(scores) == {"covgene/logDinf", "logD2"}
    np.testing.assert_allclose(scores["covgene/logDinf"], want, rtol=2e-3, atol=1e-3)


def test_make_strand_transform_handles_minus_before_plus():
    """Stranded pairs in (-, +) order sum into their own experiment column."""
    from baskerville import dataset

    targets = pd.DataFrame(
        {
            "identifier": ["a+", "a-", "b-", "b+", "c-", "c+", "u"],
            "strand_pair": [1, 0, 3, 2, 5, 4, 6],
        }
    )
    collapsed = dataset.targets_prep_strand(targets)
    assert list(collapsed["identifier"]) == ["a+", "b+", "c+", "u"]
    st = dataset.make_strand_transform(targets, collapsed)
    vals = np.array([1.0, 10.0, 20.0, 2.0, 30.0, 3.0, 4.0])
    np.testing.assert_allclose(vals @ st, [11.0, 22.0, 33.0, 4.0])


def test_gene_track_mask_junction_and_description_prefix():
    """gene_track_mask and gene_sum_tracks include JUNCTION and fall back to ASSAY: descriptions."""
    from baskerville.dataset import gene_sum_tracks, gene_track_mask

    junc = pd.DataFrame({"assay": ["junction", "rna", "chip"]})
    assert gene_track_mask(junc).tolist() == [True, True, False]
    assert gene_sum_tracks(junc).tolist() == [True, False, False]

    junc_desc = pd.DataFrame(
        {
            "assay": ["JUNCTION", "", "RNA"],
            "description": [
                "JUNCTION:donor:adipose",
                "JUNCTION:acceptor:adipose",
                "RNA:Brain",
            ],
        }
    )
    assert gene_sum_tracks(junc_desc).tolist() == [True, True, False]

    desc = pd.DataFrame(
        {"description": ["RNA:Opossum.Brain", "CHIP:H3K27ac", "CAGE:Liver", "ATAC:Gut"]}
    )
    assert gene_track_mask(desc).tolist() == [True, False, True, False]

    non_gene_desc = pd.DataFrame({"description": ["CHIP:H3K27ac", "ATAC:Gut"]})
    assert gene_track_mask(non_gene_desc).tolist() == [False, False]

    explicit = pd.DataFrame({"gene": [0, 1], "assay": ["rna", "chip"]})
    assert gene_track_mask(explicit).tolist() == [False, True]

    for bad_desc in (
        ["sample 0", "sample 1"],
        ["Sample 1: rep A", "Sample 2: rep B"],
        ["RNA:Brain", "sample 1"],
    ):
        with pytest.raises(ValueError, match="ASSAY"):
            gene_track_mask(pd.DataFrame({"description": bad_desc}))


def test_snp_folds_passes_head():
    args = argparse.Namespace(head=2, params_file="p.json", vcf_file="v.vcf")
    cmd = build_snp_cmd(args, "m.pth", 0, 1)
    assert "--head 2" in cmd
    args.head = 0
    assert "--head" not in build_snp_cmd(args, "m.pth", 0, 1).split()


def test_snp_folds_flat_release_layout_and_f_list(tmp_path):
    """fold_utils handles flat/nested layouts, duplicate --f_list checks, and asymmetric crosses."""
    from baskerville import utils
    from baskerville.helpers import fold_utils

    release = tmp_path / "models"
    for fi in (0, 1, 13):
        (release / f"f{fi}c0").mkdir(parents=True)
        (release / f"f{fi}c0" / "model_best.pth").write_bytes(b"")
    assert fold_utils.discover_model_folds(str(release)) == [0, 1, 13]
    assert utils.detect_model_folds(str(release)) == 2
    assert (
        fold_utils.fold_model_relpath(str(release), "f13c0") == "f13c0/model_best.pth"
    )

    nested = tmp_path / "train_models"
    (nested / "f0c0" / "train").mkdir(parents=True)
    (nested / "f0c0" / "train" / "model_best.pth").write_bytes(b"")
    assert fold_utils.discover_model_folds(str(nested)) == [0]
    assert utils.detect_model_folds(str(nested)) == 1
    assert (
        fold_utils.fold_model_relpath(str(nested), "f0c0")
        == "f0c0/train/model_best.pth"
    )

    # Asymmetric crosses discover actual (cross, fold) pairs independently.
    asym = tmp_path / "asym"
    for fc, nested_layout in (("f0c0", False), ("f13c0", False), ("f2c1", True)):
        d = asym / fc / "train" if nested_layout else asym / fc
        d.mkdir(parents=True)
        (d / "model_best.pth").write_bytes(b"")
    assert fold_utils.select_model_folds(str(asym), crosses=2) == [
        ("f0c0", "f0c0/model_best.pth"),
        ("f13c0", "f13c0/model_best.pth"),
        ("f2c1", "f2c1/train/model_best.pth"),
    ]

    assert fold_utils.parse_fold_list(" 0, 1, 13 ") == [0, 1, 13]
    for bad in ("", " , ", "0,-1", "0,13,13"):
        with pytest.raises(ValueError):
            fold_utils.parse_fold_list(bad)


def test_logdinf_odd_and_single_bin_local_windows():
    """window_bins=1 and odd widths include the right extent; window_bins<=0 raises."""
    ref = torch.zeros(1, 1, 8)
    alt = torch.zeros(1, 1, 8)
    alt[0, 0, 4] = 3.0  # SNP bin
    alt[0, 0, 5] = 7.0  # bin snp + 1 (included for window_bins=3, excluded for 1)
    local_mask = np.array([True])

    s1 = compute_scores_cov(
        ref, alt, ["logDinf"], local_mask=local_mask, snp_seq_bin=4, window_bins=1
    )
    np.testing.assert_allclose(s1["logDinf"], [np.log2(4.0)], rtol=2e-3)

    s3 = compute_scores_cov(
        ref, alt, ["logDinf"], local_mask=local_mask, snp_seq_bin=4, window_bins=3
    )
    np.testing.assert_allclose(s3["logDinf"], [np.log2(8.0)], rtol=2e-3)

    with pytest.raises(ValueError, match="window_bins"):
        compute_scores_cov(
            ref, alt, ["logDinf"], local_mask=local_mask, snp_seq_bin=4, window_bins=0
        )


def test_observed_bases():
    from baskerville.gene import Gene
    from baskerville.snps import allele_observed_bases

    gene = Gene("chr1", "+", {})
    gene.add_exon(10, 50)
    gene.add_exon(100, 160)
    assert allele_observed_bases(gene, 0, 200) == 100
    assert allele_observed_bases(gene, 0, 200, span=True) == 150
    assert allele_observed_bases(gene, 30, 90) == 40
    assert allele_observed_bases(gene, 0, 200, indel_size=-20, var_pos=20) == 80
    assert allele_observed_bases(gene, 0, 140, indel_size=-20, var_pos=20) == 80


def test_gene_strand_indices_and_score_gene_cov_nonadjacent_pairs():
    from baskerville import dataset
    from baskerville.gene import Gene
    from baskerville.snps import score_gene_cov

    targets = pd.DataFrame(
        {
            "identifier": ["RNA+", "RNA3+", "RNA3-", "RNA-"],
            "description": ["RNA:a", "RNA3:b", "RNA3:b", "RNA:a"],
            "assay": ["RNA", "RNA3", "RNA3", "RNA"],
            "strand_pair": [3, 2, 1, 0],
            "gene": [1, 1, 1, 1],
        }
    )
    plus_idx, minus_idx = dataset.gene_strand_indices(targets)
    assert plus_idx.tolist() == [0, 1]
    assert minus_idx.tolist() == [3, 2]
    sum_tracks = torch.tensor(dataset.gene_sum_tracks(targets), dtype=torch.bool)

    gene = Gene("chr1", "-", {"gene_id": "g"})
    gene.add_exon(0, 16)
    gene_mask = torch.ones(4, dtype=torch.bool)
    # Give each track a distinct constant value so any column swap is obvious.
    ref = torch.tensor([1.0, 2.0, 5.0, 3.0]).view(1, 4, 1).repeat(1, 1, 4)
    alt = 2 * ref
    scores = score_gene_cov(
        ref,
        alt,
        gene,
        gene_mask,
        0,
        16,
        4,
        torch.tensor(minus_idx, dtype=torch.long),
        ["covgene/logFC"],
        sum_tracks,
    )
    # Slot 0 is RNA- (value 3, density over 4 bins); slot 1 is RNA3- (value 5, sum).
    expected = np.array(
        [
            np.log2(24.0 / 4.0 + 1) - np.log2(12.0 / 4.0 + 1),
            np.log2(40.0 + 1) - np.log2(20.0 + 1),
        ],
        dtype=np.float16,
    )
    np.testing.assert_allclose(scores["covgene/logFC"], expected, rtol=1e-3)


def test_snp_gene_head_only_without_gene_coverage_tracks(model_gene_dir, test_vcf_file):
    """gene/logFC succeeds when no coverage tracks have gene=1."""
    test_dir = str(pathlib.Path(__file__).parent)
    params_file = f"{test_dir}/data/params_sc3_gene.json"
    model_file = f"{model_gene_dir}/model_best.pth"
    fasta_file = f"{test_dir}/data/sc3.fa.gz"
    gtf_file = f"{test_dir}/data/sc3_genes.gtf"

    with tempfile.TemporaryDirectory() as temp_dir:
        targets_df = pd.read_csv(
            f"{test_dir}/data/targets_sc3_me.txt", sep="\t", index_col=0
        )
        targets_df["gene"] = 0
        targets_file = f"{temp_dir}/targets.txt"
        targets_df.to_csv(targets_file, sep="\t")

        hound_snp.main(
            [
                "-f",
                fasta_file,
                "-t",
                targets_file,
                "-o",
                temp_dir,
                "-g",
                gtf_file,
                "--stats",
                "gene/logFC",
                params_file,
                model_file,
                test_vcf_file,
            ]
        )

        with h5py.File(f"{temp_dir}/scores.h5", "r") as h5f:
            assert "gene/logFC" in h5f
            assert len(h5f["snp_idx"]) > 0
            assert h5f["gene/logFC"].shape[1] == 2


def test_build_gene_masks_span_uses_any_overlap():
    from baskerville.gene import Gene
    from baskerville.snps import build_gene_masks

    gene = Gene("chr1", "+", {"gene_id": "g"})
    gene.add_exon(3, 5)
    gene.add_exon(7, 9)
    gom, gp = build_gene_masks([gene], 0, 12, 4, 3, "cpu", span=True)
    assert gp.tolist() == [[True]]
    assert gom[0, 0].tolist() == [True, True, True]


def test_compute_scores_cov_logfc_protocol():
    from baskerville.snps import compute_scores_cov

    ref = torch.tensor([[[1.0, 3.0], [1.0, 3.0], [1.0, 3.0]]])
    alt = 2 * ref
    scores = compute_scores_cov(
        ref,
        alt,
        ["covgene/logFC", "covgene/logSED"],
        exon_bins=4.0,
        sum_tracks=[False, True, True],
    )
    expected = np.array(
        [
            np.log2(8.0 / 4.0 + 1) - np.log2(4.0 / 4.0 + 1),
            np.log2(8.0 + 1) - np.log2(4.0 + 1),
            np.log2(8.0 + 1) - np.log2(4.0 + 1),
        ],
        dtype=np.float16,
    )
    np.testing.assert_allclose(scores["covgene/logFC"], expected, rtol=1e-3)
    np.testing.assert_allclose(scores["covgene/logSED"], expected, rtol=1e-3)

    cov_scores = compute_scores_cov(ref, alt, ["cov/logFC"])
    np.testing.assert_allclose(
        cov_scores["cov/logFC"], np.full(3, expected[1], dtype=np.float16), rtol=1e-3
    )
