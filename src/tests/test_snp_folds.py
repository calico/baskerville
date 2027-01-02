#!/usr/bin/env python
"""
Test hound_snp_folds workflow with both gene-agnostic and gene-specific modes.
"""

import h5py
import numpy as np
import os
import pandas as pd
import pathlib
import pysam
import pytest
import shutil
import tempfile

from baskerville.scripts.hound_snp_folds import snp_folds
from baskerville.gene import Gene
from baskerville.multi import check_progress_h5, collect_scores
from baskerville.snps import GeneSNPCluster, initialize_output_h5, write_quantiles
from baskerville.vcf import SNP


class MockArgs:
    """Mock arguments object for hound_snp_folds."""

    def __init__(self, **kwargs):
        # Default values
        self.cluster_pct = 0
        self.genome_fasta = None
        self.genes_gtf = None
        self.head = 0
        self.indel_stitch = True
        self.out_dir = "snp_out"
        self.rc = False
        self.shifts = "0"
        self.span = False
        self.snp_stats = "logSUM"
        self.targets_file = None
        self.crosses = 1
        self.conda_env = None
        self.embed = False
        self.num_folds = None
        self.fold_subset_list = None
        self.backend = "local"  # Always run jobs in-process for tests
        self.name = "snp"
        self.parallel_jobs = 1
        self.job_size = 2  # Small job size for testing
        self.queue = "geforce"
        self.norm_subdir = None  # optional normalization subdirectory

        # Override with provided kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)


def create_real_model_dir(base_dir, num_folds=2, num_crosses=1):
    """Create a real models directory structure with the pre-trained model."""
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    # Path to the real pre-trained model
    source_model = os.path.join(pathlib.Path(__file__).parent, "data", "sc3_model.pth")

    for fi in range(num_folds):
        for ci in range(num_crosses):
            fold_dir = os.path.join(models_dir, f"f{fi}c{ci}", "train")
            os.makedirs(fold_dir, exist_ok=True)

            # Copy the real model file
            model_file = os.path.join(fold_dir, "model_best.pth")
            shutil.copy2(source_model, model_file)

    return models_dir


def create_mock_vcf(vcf_file, num_snps=4, chrom="chrI"):
    """Create a simple mock VCF file with correct reference alleles."""
    # Get the correct reference file path
    test_dir = pathlib.Path(__file__).parent
    fasta_file = f"{test_dir}/data/sc3.fa.gz"

    with open(vcf_file, "w") as f:
        f.write("##fileformat=VCFv4.2\n")
        f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")

        # Get the actual reference bases
        fasta = pysam.FastaFile(fasta_file)
        for i in range(num_snps):
            pos = 1000 + i * 1000  # Use smaller positions that exist in the test genome
            snp_id = f"rs{i + 1}"
            ref = fasta.fetch(chrom, pos - 1, pos)  # 0-based indexing for pysam
            alt = "G" if ref != "G" else "C"  # Choose a different alt allele
            f.write(f"{chrom}\t{pos}\t{snp_id}\t{ref}\t{alt}\t.\t.\t.\n")
        fasta.close()


def create_mock_job_output(job_dir, snp_indices, num_targets=2, gene_mode=False):
    """Create mock job output HDF5 file."""
    os.makedirs(job_dir, exist_ok=True)
    scores_file = os.path.join(job_dir, "scores.h5")

    # Create the targets_cov.txt file that hound_snp creates
    targets_file = os.path.join(job_dir, "targets_cov.txt")
    index_names = [f"target_{i}" for i in range(num_targets)]
    targets_data = {
        "identifier": index_names,
        "description": [f"Target {i} description" for i in range(num_targets)],
        "strand": ["+"] * num_targets,
    }
    targets_df = pd.DataFrame(targets_data, index=index_names)
    targets_df.to_csv(targets_file, sep="\t")

    num_snps = len(snp_indices)

    with h5py.File(scores_file, "w") as h5f:
        # Basic SNP info
        snp_ids = [f"chrI_{1000 + i * 1000}_A_T" for i in snp_indices]
        h5f.create_dataset("snp", data=np.array(snp_ids, dtype="S"))
        h5f.create_dataset("chr", data=np.array([b"chrI"] * num_snps, dtype="S"))
        h5f.create_dataset(
            "pos", data=np.array([1000 + i * 1000 for i in snp_indices], dtype="uint32")
        )
        h5f.create_dataset("ref_allele", data=np.array([b"A"] * num_snps, dtype="S"))
        h5f.create_dataset("alt_allele", data=np.array([b"T"] * num_snps, dtype="S"))

        # No targets group - targets file is copied separately

        if gene_mode:
            # Gene-specific mode
            gene_ids = [f"gene_{i}" for i in range(2)]  # 2 genes for testing
            h5f.create_dataset("gene_ids", data=np.array(gene_ids, dtype="S"))

            # Create SNP-gene pairs (each SNP associated with each gene)
            num_pairs = num_snps * len(gene_ids)
            snp_idx = np.repeat(range(num_snps), len(gene_ids))
            gene_idx = np.tile(range(len(gene_ids)), num_snps)

            h5f.create_dataset("snp_idx", data=snp_idx.astype(np.int32))
            h5f.create_dataset("gene_idx", data=gene_idx.astype(np.int32))

            # Score data (one score per SNP-gene pair)
            scores = np.random.randn(num_pairs, num_targets).astype(np.float32)
            h5f.create_dataset("covgene/logSUM", data=scores)

        else:
            # Gene-agnostic mode (direct SNP scoring)
            scores = np.random.randn(num_snps, num_targets).astype(np.float32)
            h5f.create_dataset("cov/logSUM", data=scores)


def test_snp_folds_genome():
    """Test hound_snp_folds workflow in gene-agnostic mode with real model."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create test files
        vcf_file = os.path.join(temp_dir, "test.vcf")
        create_mock_vcf(vcf_file, num_snps=4)

        # Create models directory structure with real model
        models_dir = create_real_model_dir(temp_dir, num_folds=2, num_crosses=1)

        # Create output directory
        out_dir = os.path.join(temp_dir, "snp_out")

        # Real args for actual execution
        args = MockArgs(
            params_file=f"{pathlib.Path(__file__).parent}/data/params_sc3.json",
            models_dir=models_dir,
            vcf_file=vcf_file,
            out_dir=out_dir,
            job_size=2,  # 2 SNPs per job, so 2 jobs total
            num_folds=2,
            crosses=1,
            targets_file=f"{pathlib.Path(__file__).parent}/data/targets_sc3_ac.txt",
            genome_fasta=f"{pathlib.Path(__file__).parent}/data/sc3.fa.gz",
        )

        # Run the real workflow
        snp_folds(args)

        # Verify outputs were created
        for fi in range(2):  # 2 folds
            fold_out_dir = os.path.join(out_dir, f"f{fi}c0")
            final_scores_file = os.path.join(fold_out_dir, "scores.h5")

            assert os.path.exists(final_scores_file), (
                f"Missing final scores file for fold {fi}"
            )

            # Verify the final scores file has correct structure
            with h5py.File(final_scores_file, "r") as h5f:
                assert "snp" in h5f
                assert "cov/logSUM" in h5f
                assert "gene_ids" not in h5f  # Should not be in gene-agnostic mode

                # Should have all 4 SNPs
                assert len(h5f["snp"]) == 4
                assert h5f["cov/logSUM"].shape[0] == 4

                # Verify we have actual predicted scores (not just zeros)
                scores = h5f["cov/logSUM"][:]
                assert np.any(scores != 0), (
                    "All scores are zero - model may not be working"
                )

                # Check quantile datasets
                for stat in ["logSUM"]:
                    quantiles_key = f"cov/{stat}_quantiles"
                    assert quantiles_key in h5f, f"Missing '{quantiles_key}' dataset"

                # Check that quantiles array exists
                assert "quantiles" in h5f, "Missing 'quantiles' dataset"

        # Verify ensemble output
        ensemble_dir = os.path.join(out_dir, "ensemble")
        ensemble_scores_file = os.path.join(ensemble_dir, "scores.h5")
        assert os.path.exists(ensemble_scores_file), "Missing ensemble scores file"


def test_snp_folds_gene():
    """Test hound_snp_folds workflow in gene-specific mode using real model execution."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Use the real test VCF file we created
        test_dir = pathlib.Path(__file__).parent
        vcf_file = f"{test_dir}/data/sc3_snps.vcf"
        gtf_file = f"{test_dir}/data/sc3_genes.gtf"

        # Create models directory structure with real model
        models_dir = create_real_model_dir(temp_dir, num_folds=2, num_crosses=1)

        # Create output directory
        out_dir = os.path.join(temp_dir, "snp_out")

        # Args for gene-specific mode (real execution)
        args = MockArgs(
            params_file=f"{pathlib.Path(__file__).parent}/data/params_sc3.json",
            models_dir=models_dir,
            vcf_file=vcf_file,
            out_dir=out_dir,
            job_size=4,  # Process all 4 SNPs in one job to avoid zero-score issues
            num_folds=2,
            crosses=1,
            genes_gtf=gtf_file,  # This triggers gene-specific mode
            targets_file=f"{pathlib.Path(__file__).parent}/data/targets_sc3_ac.txt",
            genome_fasta=f"{pathlib.Path(__file__).parent}/data/sc3.fa.gz",
            processes=1,  # Use single process for test stability
        )
        args.snp_stats = "covgene/logSUM"

        # Run the workflow with real execution
        snp_folds(args)

        # Verify outputs were created
        for fi in range(2):  # 2 folds
            fold_out_dir = os.path.join(out_dir, f"f{fi}c0")
            final_scores_file = os.path.join(fold_out_dir, "scores.h5")

            assert os.path.exists(final_scores_file), (
                f"Missing final scores file for fold {fi}"
            )

            # Verify the final scores file has correct structure for gene-specific mode
            with h5py.File(final_scores_file, "r") as h5f:
                assert "snp" in h5f
                assert "gene_ids" in h5f, "Should have gene_ids in gene-specific mode"
                assert "snp_idx" in h5f
                assert "gene_idx" in h5f
                assert "covgene/logSUM" in h5f

                # Check quantile datasets
                assert "quantiles" in h5f, "Missing 'quantiles' dataset"
                assert "covgene/logSUM_quantiles" in h5f, (
                    "Missing covgene/logSUM_quantiles"
                )

                print(
                    f"Fold {fi} - SNPs: {len(h5f['snp'])}, Genes: {len(h5f['gene_ids'])}"
                )
                print(f"Fold {fi} - SNP-gene pairs: {len(h5f['snp_idx'])}")

                # Should have all 4 SNPs and some genes (we found 7 genes in our test)
                assert len(h5f["snp"]) == 4
                assert len(h5f["gene_ids"]) > 0, "Should have found some genes"

                # Should have SNP-gene pairs
                assert len(h5f["snp_idx"]) > 0, "Should have found SNP-gene overlaps"
                assert len(h5f["gene_idx"]) > 0, "Should have found SNP-gene overlaps"
                assert h5f["covgene/logSUM"].shape[0] > 0, (
                    "Should have scores for SNP-gene pairs"
                )

                # Verify index ranges are correct
                assert np.max(h5f["snp_idx"][:]) < 4, "SNP indices should be < 4"
                assert np.max(h5f["gene_idx"][:]) < len(h5f["gene_ids"]), (
                    "Gene indices should be < number of genes"
                )

        # Verify ensemble output
        ensemble_dir = os.path.join(out_dir, "ensemble")
        ensemble_scores_file = os.path.join(ensemble_dir, "scores.h5")
        assert os.path.exists(ensemble_scores_file), "Missing ensemble scores file"

        # Verify ensemble file structure
        with h5py.File(ensemble_scores_file, "r") as h5f:
            assert "snp" in h5f
            assert "gene_ids" in h5f, (
                "Ensemble should have gene_ids in gene-specific mode"
            )
            assert "snp_idx" in h5f
            assert "gene_idx" in h5f
            assert "covgene/logSUM" in h5f

            print(f"Ensemble - SNPs: {len(h5f['snp'])}, Genes: {len(h5f['gene_ids'])}")
            print(f"Ensemble - SNP-gene pairs: {len(h5f['snp_idx'])}")

            # Should have all 4 SNPs and some genes
            assert len(h5f["snp"]) == 4
            assert len(h5f["gene_ids"]) > 0, "Ensemble should have found some genes"


def test_collect_scores_mode_detection():
    """Test that collect_scores correctly detects gene-agnostic vs gene-specific modes."""
    with tempfile.TemporaryDirectory() as temp_dir:
        # Test gene-agnostic mode detection
        job_dir = os.path.join(temp_dir, "gene_agnostic", "job0")
        create_mock_job_output(job_dir, [0, 1], gene_mode=False)

        out_dir = os.path.join(temp_dir, "gene_agnostic")
        collect_scores(out_dir, 1)

        final_file = os.path.join(out_dir, "scores.h5")
        with h5py.File(final_file, "r") as h5f:
            assert "gene_ids" not in h5f
            assert "snp_idx" not in h5f
            assert "gene_idx" not in h5f

        # Test gene-specific mode detection
        job_dir = os.path.join(temp_dir, "gene_specific", "job0")
        create_mock_job_output(job_dir, [0, 1], gene_mode=True)

        out_dir = os.path.join(temp_dir, "gene_specific")
        collect_scores(out_dir, 1)

        final_file = os.path.join(out_dir, "scores.h5")
        with h5py.File(final_file, "r") as h5f:
            assert "gene_ids" in h5f
            assert "snp_idx" in h5f
            assert "gene_idx" in h5f


def test_collect_scores_gene_mode_index_remapping():
    """Test that collect_scores correctly remaps indices in gene-specific mode."""
    with tempfile.TemporaryDirectory() as temp_dir:
        out_dir = temp_dir

        # Create two jobs with overlapping gene sets but different SNPs
        # Job 0: SNPs 0-1, Genes 0-1 (gene_0, gene_1)
        job0_dir = os.path.join(out_dir, "job0")
        create_mock_job_output(job0_dir, [0, 1], gene_mode=True)

        # Job 1: SNPs 2-3, Genes 0-1 (same genes, different SNPs)
        job1_dir = os.path.join(out_dir, "job1")
        create_mock_job_output(job1_dir, [2, 3], gene_mode=True)

        # Collect scores
        collect_scores(out_dir, 2)

        # Verify the final output
        final_file = os.path.join(out_dir, "scores.h5")
        with h5py.File(final_file, "r") as h5f:
            # Should have 4 SNPs total
            assert len(h5f["snp"]) == 4

            # Should have 2 unique genes
            assert len(h5f["gene_ids"]) == 2

            # Should have 4 SNPs × 2 genes = 8 pairs
            assert len(h5f["snp_idx"]) == 8
            assert len(h5f["gene_idx"]) == 8

            # Verify index ranges
            snp_idx = h5f["snp_idx"][:]
            gene_idx = h5f["gene_idx"][:]

            assert np.min(snp_idx) >= 0
            assert np.max(snp_idx) < 4  # SNP indices should be 0-3
            assert np.min(gene_idx) >= 0
            assert np.max(gene_idx) < 2  # Gene indices should be 0-1

            # Verify all SNPs are represented
            unique_snp_indices = np.unique(snp_idx)
            assert len(unique_snp_indices) == 4
            assert set(unique_snp_indices) == {0, 1, 2, 3}

            # Verify all genes are represented
            unique_gene_indices = np.unique(gene_idx)
            assert len(unique_gene_indices) == 2
            assert set(unique_gene_indices) == {0, 1}


def test_collect_scores_gene_mode_duplicate_snp_ids(tmp_path):
    for ji, alts in enumerate([("C", "G"), ("T",)]):
        job_dir = tmp_path / f"job{ji}"
        job_dir.mkdir()
        snps = [SNP.from_fields("chrI", 1000, "A", alt) for alt in alts]
        cluster = GeneSNPCluster()
        cluster.add_gene(Gene("chrI", "+", {"gene_id": "g1"}))
        for snp in reversed(snps):
            cluster.add_snp(snp)
        with initialize_output_h5(
            job_dir,
            snps,
            1,
            1,
            1,
            gene_stats=["gene/logSUM"],
            gene_depth=1,
            genesnp_clusters=[cluster],
        ) as shard:
            shard["gene/logSUM"][:] = 1
            shard["progress_status"][()] = b"completed"
        assert check_progress_h5(job_dir / "scores.h5")

    collect_scores(tmp_path, 2)
    with h5py.File(tmp_path / "scores.h5") as merged:
        np.testing.assert_array_equal(merged["snp"][:], [b"chrI:1000"] * 3)
        np.testing.assert_array_equal(merged["snp_idx"][:], [1, 0, 2])
        assert list(merged["alt_allele"][:][merged["snp_idx"][:]]) == [b"G", b"C", b"T"]


def test_legacy_shard_resume_with_duplicate_ids(tmp_path):
    job_dir = tmp_path / "job0"
    create_mock_job_output(job_dir, [0, 1], gene_mode=True)
    path = job_dir / "scores.h5"
    with h5py.File(path, "r+") as shard:
        shard["progress_status"] = b"completed"
    assert check_progress_h5(path)

    with h5py.File(path, "r+") as shard:
        shard["snp"][0] = shard["snp"][1]
        shard["snp_idx"][:] = 1
    assert not check_progress_h5(path)
    with pytest.raises(ValueError, match="Rescore this shard"):
        collect_scores(tmp_path, 1)


@pytest.mark.parametrize(("job", "invalid_index"), [(0, 2), (1, -1)])
def test_collect_rejects_snp_index_outside_shard(tmp_path, job, invalid_index):
    for ji in range(2):
        create_mock_job_output(
            tmp_path / f"job{ji}", [2 * ji, 2 * ji + 1], gene_mode=True
        )
    with h5py.File(tmp_path / f"job{job}" / "scores.h5", "r+") as shard:
        shard["snp_idx"][0] = invalid_index
    with pytest.raises(ValueError, match=rf"job{job}/scores.h5.*snp_idx"):
        collect_scores(tmp_path, 2)
    assert not (tmp_path / "scores.h5").exists()


if __name__ == "__main__":
    pytest.main([__file__])


def _gcp_output_dir(monkeypatch, tmp_path, script, *options):
    """Run a *_folds script with --backend gcp up to its first resume check and
    return the output dir it chose. Staging, image lookup, the runner and GCS are
    stubbed out."""
    import importlib
    import sys

    from baskerville.helpers import stage_cache

    module = importlib.import_module(f"baskerville.scripts.{script}")
    model_dir = tmp_path / "models" / "f0c0" / "train"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model_best.pth").touch()

    class Resumed(Exception):
        pass

    def resume_check(gcs_uri, status):
        raise Resumed(gcs_uri)

    staged = lambda path, type_, **kw: ("a" * 64, f"/cache/{type_}")
    for name, stub in [
        ("resolve_project", lambda project: "project"),
        ("resolve_image_arg", lambda *a, **kw: None),
        ("announce_gcp_image", lambda *a, **kw: None),
        ("make_runner", lambda args, **kw: None),
    ]:
        monkeypatch.setattr(module, name, stub, raising=False)
    monkeypatch.setattr(stage_cache, "read_run_marker", lambda path: None)
    monkeypatch.setattr(stage_cache, "cache_prefix", lambda: "gs://cache")
    monkeypatch.setattr(stage_cache, "output_prefix", lambda: "gs://out")
    monkeypatch.setattr(stage_cache, "stage_file", staged)
    monkeypatch.setattr(stage_cache, "stage_dir", staged)
    monkeypatch.setattr(stage_cache, "check_progress_h5_gcs", resume_check)

    test_dir = pathlib.Path(__file__).parent
    if script == "hound_ism_bed_folds":
        data_file = tmp_path / "regions.bed"
        data_file.write_text("chrI\t1000\t1100\n")
    else:
        data_file = test_dir / "data" / "sc3_snps.vcf"
    argv = [script, "--backend", "gcp", "-f", f"{test_dir}/data/sc3.fa.gz"]
    argv += ["-t", f"{test_dir}/data/targets_sc3_me.txt", *options]
    argv += [f"{test_dir}/data/params_sc3.json", str(tmp_path / "models")]
    argv += [str(data_file)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(Resumed) as resumed:
        module.main()
    return str(resumed.value).rsplit("/f0c0/", 1)[0]


@pytest.mark.parametrize(
    "script,option",
    [
        ("hound_snp_folds", ["-j", "2"]),
        ("hound_snp_folds", ["-m", "bfloat16"]),
        ("hound_snp_folds", ["--allow_tf32"]),
        ("hound_ism_snp_folds", ["-m", "bfloat16"]),
        ("hound_ism_snp_folds", ["--allow_tf32"]),
        ("hound_ism_bed_folds", ["-m", "bfloat16"]),
        ("hound_ism_bed_folds", ["--allow_tf32"]),
    ],
)
def test_folds_gcp_output_dir_keyed_on_command(monkeypatch, tmp_path, script, option):
    """Changing scoring options or job size must not resume another run's shards."""
    base = _gcp_output_dir(monkeypatch, tmp_path, script)
    assert _gcp_output_dir(monkeypatch, tmp_path, script) == base
    assert _gcp_output_dir(monkeypatch, tmp_path, script, *option) != base


def test_collect_coverage_without_gene_pairs(tmp_path):
    job_dir = tmp_path / "job0"
    create_mock_job_output(job_dir, [0])
    with h5py.File(job_dir / "scores.h5", "r+") as h5:
        coverage = h5["cov/logSUM"][:]
        h5["gene_ids"] = np.array([], dtype="S")
        h5["gene_idx"] = h5["snp_idx"] = np.array([], dtype=np.int32)
        h5.create_dataset("covgene/logFC", shape=(0, 1), dtype="float16")
        write_quantiles(h5, ["covgene/logFC"])
    collect_scores(str(tmp_path), 1)
    with h5py.File(tmp_path / "scores.h5") as h5:
        np.testing.assert_equal(h5["cov/logSUM"][:], coverage)
        assert h5["covgene/logFC"].shape == (0, 1)
        thresholds = h5["covgene/logFC_quantiles"][:]
        assert thresholds.shape == (1, len(h5["quantiles"]))
        assert np.isnan(thresholds).all()


def test_snp_folds_local_resume_requires_matching_cmd(tmp_path, monkeypatch):
    """Local shard resume rejects stale/unmarked shards when scoring options change."""
    from baskerville.scripts import hound_snp_folds as hsf

    models_dir = tmp_path / "models"
    (models_dir / "f0c0").mkdir(parents=True)
    (models_dir / "f0c0" / "model_best.pth").write_bytes(b"")
    vcf_file = tmp_path / "test.vcf"
    create_mock_vcf(str(vcf_file), num_snps=1)
    out_dir = tmp_path / "snp_out"
    job_dir = out_dir / "f0c0" / "job0"
    job_dir.mkdir(parents=True)
    scores_file = job_dir / "scores.h5"
    with h5py.File(scores_file, "w") as h5f:
        h5f.create_dataset("progress_status", data=b"completed")
    (job_dir / "cmd.txt").write_text("stale command")

    ran = []
    unlinked_before_run = []

    def fake_exec(cmds, *a, **kw):
        unlinked_before_run.append(not scores_file.exists())
        ran.extend(cmds)
        if cmds:
            with h5py.File(scores_file, "w") as h5f:
                h5f.create_dataset("progress_status", data=b"completed")

    monkeypatch.setattr(hsf, "slurmrunner", None)
    monkeypatch.setattr(hsf.utils, "exec_par", fake_exec)
    monkeypatch.setattr(hsf, "check_progress_h5", lambda p, *a: os.path.exists(p))
    monkeypatch.setattr(hsf, "collect_scores", lambda *a, **kw: None)
    monkeypatch.setattr(hsf, "ensemble_scores", lambda *a, **kw: None)

    args = MockArgs(
        params_file=f"{pathlib.Path(__file__).parent}/data/params_sc3.json",
        models_dir=str(models_dir),
        vcf_file=str(vcf_file),
        out_dir=str(out_dir),
        head=2,
        snp_stats="logDinf",
    )
    hsf.snp_folds(args)
    assert len(ran) == 1
    assert "--head 2" in ran[0] and "--stats logDinf" in ran[0]
    assert unlinked_before_run == [True]

    # Completed shard matching cmd.txt is skipped on rerun.
    ran.clear()
    hsf.snp_folds(args)
    assert ran == []


def test_ism_folds_gcs_marker_uses_discovered_flat_relpath(tmp_path, monkeypatch):
    """In GCS marker mode, flat f13c0/model_best.pth is passed verbatim instead of train/."""
    import sys
    from types import SimpleNamespace
    from baskerville.helpers import stage_cache
    from baskerville.scripts import hound_ism_snp_folds as hisf

    class FakeBucket:
        def list_blobs(self, prefix):
            return [SimpleNamespace(name="out/run1/f13c0/model_best.pth")]

    class FakeClient:
        def bucket(self, name):
            return FakeBucket()

    class CapturedJob(Exception):
        pass

    monkeypatch.setattr(stage_cache, "Client", FakeClient)
    monkeypatch.setattr(
        stage_cache,
        "read_run_marker",
        lambda path: {"output_dir_gcs": "gs://bucket/out/run1"},
    )
    monkeypatch.setattr(stage_cache, "apply_run_marker", lambda args, marker: [])
    monkeypatch.setattr(stage_cache, "cache_prefix", lambda: "gs://cache")
    monkeypatch.setattr(stage_cache, "output_prefix", lambda: "gs://out")
    monkeypatch.setattr(
        stage_cache,
        "stage_file",
        lambda path, type_, **kw: ("a" * 64, f"/cache/{type_}"),
    )
    monkeypatch.setattr(stage_cache, "check_progress_h5_gcs", lambda *a, **kw: False)
    monkeypatch.setattr(hisf, "resolve_image_arg", lambda *a, **kw: None)
    monkeypatch.setattr(hisf, "announce_gcp_image", lambda *a, **kw: None)

    class StopRunner:
        def Job(self, cmd, *a, **kw):
            raise CapturedJob(cmd)

    monkeypatch.setattr(hisf, "make_runner", lambda args, **kw: StopRunner())
    test_dir = pathlib.Path(__file__).parent
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "hound_ism_snp_folds",
            "--backend",
            "gcp",
            "-f",
            f"{test_dir}/data/sc3.fa.gz",
            "-t",
            f"{test_dir}/data/targets_sc3_me.txt",
            f"{test_dir}/data/params_sc3.json",
            str(tmp_path / "models"),
            f"{test_dir}/data/sc3_snps.vcf",
        ],
    )
    with pytest.raises(CapturedJob) as exc:
        hisf.main()
    assert "/workspace/models/f13c0/model_best.pth" in str(exc.value)
    assert "/workspace/models/f13c0/train/model_best.pth" not in str(exc.value)
