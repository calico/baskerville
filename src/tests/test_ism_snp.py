import os
import pathlib
import tempfile
import pytest

import h5py
import numpy as np
import pandas as pd

from baskerville.scripts import hound_ism_snp


@pytest.fixture(scope="module")
def ism_output(static_model_dir):
    """Fixture that runs ISM once and provides the output file for multiple tests."""
    test_dir = str(pathlib.Path(__file__).parent)
    params_file = f"{test_dir}/data/params_sc3.json"
    model_file = f"{static_model_dir}/sc3_model.pth"
    fasta_file = f"{test_dir}/data/sc3.fa.gz"
    targets_file = f"{test_dir}/data/targets_sc3_me.txt"
    vcf_file = f"{test_dir}/data/sc3_snps.vcf"

    with tempfile.TemporaryDirectory() as temp_dir:
        cmd = [
            "-f",
            fasta_file,
            "-t",
            targets_file,
            "-o",
            temp_dir,
            "-l",
            "20",  # Short mutation length for faster testing
            "--stats",
            "logSUM,logD2",
            "--rc",
            "--shifts",
            "0",
            params_file,
            model_file,
            vcf_file,
        ]

        hound_ism_snp.main(cmd)

        scores_file = f"{temp_dir}/scores.h5"

        yield scores_file


def test_ism_snp_basic(ism_output):
    """Test basic hound_ism_snp functionality using shared ISM output."""
    scores_file = ism_output

    # Check output file exists
    assert os.path.exists(scores_file)

    # Verify output structure
    with h5py.File(scores_file, "r") as h5f:
        # Check basic datasets
        assert "label" in h5f
        assert "ref" in h5f
        assert "alt" in h5f

        # Check ref and alt groups have the expected datasets
        ref_group = h5f["ref"]
        alt_group = h5f["alt"]

        assert "seqs" in ref_group
        assert "cov/logSUM" in ref_group
        assert "cov/logD2" in ref_group

        assert "seqs" in alt_group
        assert "cov/logSUM" in alt_group
        assert "cov/logD2" in alt_group

        # Check dimensions
        num_snps = len(h5f["label"])  # One label per SNP
        mut_len = 20
        num_nucleotides = 4
        num_targets = 2  # from targets_sc3_me.txt

        assert ref_group["seqs"].shape == (num_snps, num_nucleotides, mut_len)
        assert ref_group["cov/logSUM"].shape == (
            num_snps,
            mut_len,
            num_nucleotides,
            num_targets,
        )
        assert ref_group["cov/logD2"].shape == (
            num_snps,
            mut_len,
            num_nucleotides,
            num_targets,
        )

        # Check alt group has same shapes
        assert alt_group["seqs"].shape == ref_group["seqs"].shape
        assert alt_group["cov/logSUM"].shape == ref_group["cov/logSUM"].shape
        assert alt_group["cov/logD2"].shape == ref_group["cov/logD2"].shape

        # Check data types
        assert ref_group["cov/logSUM"].dtype == np.float16
        assert ref_group["cov/logD2"].dtype == np.float16
        assert ref_group["seqs"].dtype == bool
        assert alt_group["cov/logSUM"].dtype == np.float16
        assert alt_group["cov/logD2"].dtype == np.float16
        assert alt_group["seqs"].dtype == bool

        # Verify scores exist and are finite for both ref and alt
        ref_logsum_scores = ref_group["cov/logSUM"][:]
        ref_logd2_scores = ref_group["cov/logD2"][:]
        alt_logsum_scores = alt_group["cov/logSUM"][:]
        alt_logd2_scores = alt_group["cov/logD2"][:]

        assert not np.all(ref_logsum_scores == 0), "All ref logSUM scores are zero"
        assert not np.all(ref_logd2_scores == 0), "All ref logD2 scores are zero"
        assert not np.all(alt_logsum_scores == 0), "All alt logSUM scores are zero"
        assert not np.all(alt_logd2_scores == 0), "All alt logD2 scores are zero"

        assert np.all(np.isfinite(ref_logsum_scores)), (
            "ref logSUM contains non-finite values"
        )
        assert np.all(np.isfinite(ref_logd2_scores)), (
            "ref logD2 contains non-finite values"
        )
        assert np.all(np.isfinite(alt_logsum_scores)), (
            "alt logSUM contains non-finite values"
        )
        assert np.all(np.isfinite(alt_logd2_scores)), (
            "alt logD2 contains non-finite values"
        )


def test_ism_snp_sequence_encoding(ism_output):
    """Test that sequence encoding works correctly using shared ISM output."""
    scores_file = ism_output

    with h5py.File(scores_file, "r") as h5f:
        ref_seqs = h5f["ref"]["seqs"][:]
        alt_seqs = h5f["alt"]["seqs"][:]

        # Each position should have exactly one nucleotide set to True
        for seqs, seq_type in [(ref_seqs, "ref"), (alt_seqs, "alt")]:
            for seq_idx in range(seqs.shape[0]):
                for pos_idx in range(seqs.shape[2]):  # shape is now [seq, channel, pos]
                    pos_sum = np.sum(seqs[seq_idx, :, pos_idx])  # sum across channels
                    assert pos_sum == 1, (
                        f"Position {pos_idx} in {seq_type} sequence {seq_idx} has {pos_sum} nucleotides, expected 1"
                    )


def test_ism_snp_score_patterns(ism_output):
    """Test that ISM scores show expected patterns using shared ISM output."""
    scores_file = ism_output

    with h5py.File(scores_file, "r") as h5f:
        ref_seqs = h5f["ref"]["seqs"][:]
        alt_seqs = h5f["alt"]["seqs"][:]
        ref_scores = h5f["ref"]["cov/logSUM"][:]
        alt_scores = h5f["alt"]["cov/logSUM"][:]

        # Check that reference positions (where the sequence has the nucleotide)
        # don't have scores (should be zero because we skip non-reference)
        for seqs, scores, seq_type in [
            (ref_seqs, ref_scores, "ref"),
            (alt_seqs, alt_scores, "alt"),
        ]:
            for seq_idx in range(seqs.shape[0]):
                for pos_idx in range(seqs.shape[2]):  # shape is now [seq, channel, pos]
                    for nuc_idx in range(4):
                        if seqs[seq_idx, nuc_idx, pos_idx]:  # Reference nucleotide
                            # All scores for this position should be zero (not computed)
                            ref_pos_scores = scores[seq_idx, pos_idx, nuc_idx, :]
                            assert np.all(ref_pos_scores == 0), (
                                f"{seq_type} reference position has non-zero scores: {ref_pos_scores}"
                            )
                        else:  # Alternative nucleotide
                            # Should have actual scores (non-zero for at least some)
                            alt_pos_scores = scores[seq_idx, pos_idx, nuc_idx, :]
                            # Note: scores could legitimately be zero, so we just check they're finite
                            assert np.all(np.isfinite(alt_pos_scores)), (
                                f"Non-finite {seq_type} alternative scores: {alt_pos_scores}"
                            )


def test_ism_snp_mutation_regions(static_model_dir):
    """Test ISM SNP with custom mutation regions."""
    test_dir = str(pathlib.Path(__file__).parent)
    params_file = f"{test_dir}/data/params_sc3.json"
    model_file = f"{static_model_dir}/sc3_model.pth"
    fasta_file = f"{test_dir}/data/sc3.fa.gz"
    targets_file = f"{test_dir}/data/targets_sc3_me.txt"
    vcf_file = f"{test_dir}/data/sc3_snps.vcf"

    # Create temporary output directory
    with tempfile.TemporaryDirectory() as temp_dir:
        cmd = [
            "-f",
            fasta_file,
            "-t",
            targets_file,
            "-o",
            temp_dir,
            "-u",
            "5",  # 5 upstream
            "-d",
            "10",  # 10 downstream
            "--stats",
            "logSUM",
            params_file,
            model_file,
            vcf_file,
        ]

        hound_ism_snp.main(cmd)

        # Check output file exists
        scores_file = f"{temp_dir}/scores.h5"
        assert os.path.exists(scores_file)

        # Verify mutation length is correctly set
        with h5py.File(scores_file, "r") as h5f:
            expected_mut_len = 15  # 5 + 10
            assert (
                h5f["ref"]["seqs"].shape[2] == expected_mut_len
            )  # shape is [seq, channel, pos]
            assert h5f["ref"]["cov/logSUM"].shape[1] == expected_mut_len
            assert (
                h5f["alt"]["seqs"].shape[2] == expected_mut_len
            )  # shape is [seq, channel, pos]
            assert h5f["alt"]["cov/logSUM"].shape[1] == expected_mut_len


@pytest.mark.parametrize("stat", ["cov/logSUM", "covgene/logSUM"])
def test_ism_snp_gene_track_selection(static_model_dir, stat):
    """Only covgene/ scores require gene-track metadata and select gene tracks."""
    test_dir = str(pathlib.Path(__file__).parent)
    params_file = f"{test_dir}/data/params_sc3.json"
    model_file = f"{static_model_dir}/sc3_model.pth"
    fasta_file = f"{test_dir}/data/sc3.fa.gz"
    gtf_file = f"{test_dir}/data/sc3_genes.gtf"
    vcf_file = f"{test_dir}/data/sc3_snps.vcf"

    with tempfile.TemporaryDirectory() as temp_dir:
        # mark the second track as non-gene
        targets_df = pd.read_csv(
            f"{test_dir}/data/targets_sc3_me.txt", sep="\t", index_col=0
        )
        targets_df.loc[1, "strand_pair"] = 1
        targets_df.loc[1, "gene"] = 0
        if stat.startswith("covgene/"):
            expected_targets = ["H3K4ME3_S0"]
        else:
            targets_df = targets_df.drop(columns="gene")
            expected_targets = list(targets_df.identifier)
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
            "-l",
            "10",
            "--stats",
            stat,
            params_file,
            model_file,
            vcf_file,
        ]

        hound_ism_snp.main(cmd)

        with h5py.File(f"{temp_dir}/scores.h5", "r") as h5f:
            assert h5f[f"ref/{stat}"].shape[-1] == len(expected_targets)
            assert h5f[f"alt/{stat}"].shape[-1] == len(expected_targets)
        for name in ["targets_cov.txt", "targets_covgene.txt"]:
            if name == "targets_covgene.txt" and not stat.startswith("covgene/"):
                assert not os.path.exists(f"{temp_dir}/{name}")
                continue
            out_df = pd.read_csv(f"{temp_dir}/{name}", sep="\t", index_col=0)
            assert list(out_df.identifier) == expected_targets


def test_ism_snp_bfloat16(static_model_dir, capsys):
    """-m bfloat16 runs (predictions cast to float32 for scoring) and warns."""
    test_dir = str(pathlib.Path(__file__).parent)
    with tempfile.TemporaryDirectory() as temp_dir:
        cmd = [
            "-f",
            f"{test_dir}/data/sc3.fa.gz",
            "-t",
            f"{test_dir}/data/targets_sc3_me.txt",
            "-o",
            temp_dir,
            "-l",
            "4",
            "--stats",
            "logSUM",
            "-m",
            "bfloat16",
            f"{test_dir}/data/params_sc3.json",
            f"{static_model_dir}/sc3_model.pth",
            f"{test_dir}/data/sc3_snps.vcf",
        ]
        hound_ism_snp.main(cmd)
        assert "WARNING: --mix_dtype bfloat16" in capsys.readouterr().err


def test_ism_snp_indel_uses_allele_mask_and_bins(static_model_dir, monkeypatch):
    """Alternate-allele ISM adjusts both gene_out_mask and gene_bins for indels."""
    import gzip

    from baskerville import ism

    test_dir = str(pathlib.Path(__file__).parent)
    with tempfile.TemporaryDirectory() as temp_dir:
        with gzip.open(f"{test_dir}/data/sc3.fa.gz", "rt") as fin:
            lines = [line.strip() for line in fin]
        chrom = lines[0][1:].split()[0]
        seq = "".join(lines[1:])
        # Anchor at 1-based pos 8001 (0-based 8000): delete 32 bases overlapping an exon.
        ref_allele = seq[8000:8033]
        alt_allele = ref_allele[0]
        vcf_file = f"{temp_dir}/del.vcf"
        with open(vcf_file, "w") as fout:
            fout.write("##fileformat=VCFv4.2\n")
            fout.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
            fout.write(f"{chrom}\t8001\tdel32\t{ref_allele}\t{alt_allele}\t.\t.\t.\n")

        gtf_file = f"{temp_dir}/exon.gtf"
        # 64-bp exon [8001, 8065) -> 2 bins on ref, 1 bin (32 bp) after 32-bp deletion.
        with open(gtf_file, "w") as fout:
            fout.write(f'{chrom}\tt\texon\t8002\t8065\t.\t+\t.\tgene_id "g1";\n')

        calls = []
        orig_compute = ism.ISM.compute

        def spy(self, *args, **kwargs):
            calls.append(
                (
                    kwargs["gene_out_mask"].clone(),
                    kwargs["gene_presence"].clone(),
                    list(kwargs["gene_bins"]),
                )
            )
            return orig_compute(self, *args, **kwargs)

        monkeypatch.setattr(ism.ISM, "compute", spy)

        hound_ism_snp.main(
            [
                "-f",
                f"{test_dir}/data/sc3.fa.gz",
                "-t",
                f"{test_dir}/data/targets_sc3_me.txt",
                "-o",
                temp_dir,
                "-g",
                gtf_file,
                "-l",
                "2",
                "--stats",
                "covgene/logFC",
                f"{test_dir}/data/params_sc3.json",
                f"{static_model_dir}/sc3_model.pth",
                vcf_file,
            ]
        )

        assert len(calls) == 2
        ref_gom, ref_gp, ref_bins = calls[0]
        alt_gom, alt_gp, alt_bins = calls[1]
        assert ref_gp.tolist() == [[True]]
        assert alt_gp.tolist() == [[True]]
        assert ref_bins[0] == pytest.approx(2.0)
        assert alt_bins[0] == pytest.approx(1.0)
        assert alt_gom[0, 0].sum().item() == ref_gom[0, 0].sum().item() - 1


@pytest.mark.parametrize(
    "extra_flags,expected",
    [
        ([], [True]),
        (["--allow_tf32"], [False]),
        (["-m", "bfloat16"], []),
    ],
)
def test_ism_snp_cli_configures_float32_precision(
    static_model_dir, monkeypatch, tmp_path, extra_flags, expected
):
    """hound_ism_snp configures strict IEEE under float32 unless --allow_tf32 is passed."""
    test_dir = str(pathlib.Path(__file__).parent)
    calls = []
    monkeypatch.setattr(
        hound_ism_snp.snps,
        "configure_float32_precision",
        lambda *, strict_ieee: calls.append(strict_ieee),
    )
    hound_ism_snp.main(
        [
            "-f",
            f"{test_dir}/data/sc3.fa.gz",
            "-t",
            f"{test_dir}/data/targets_sc3_me.txt",
            "-o",
            str(tmp_path),
            "-l",
            "2",
            "--stats",
            "logSUM",
            *extra_flags,
            f"{test_dir}/data/params_sc3.json",
            f"{static_model_dir}/sc3_model.pth",
            f"{test_dir}/data/sc3_snps.vcf",
        ]
    )
    assert calls == expected


def test_ism_snp_folds_passes_allow_tf32():
    import argparse
    from baskerville.scripts.hound_ism_snp_folds import build_ism_snp_cmd

    args = argparse.Namespace(
        mut_down=0,
        genome_fasta="g.fa",
        genes_gtf=None,
        head=0,
        mut_len=128,
        mix_dtype="float32",
        allow_tf32=True,
        compile=False,
        rc=False,
        shifts="0",
        snp_stats="logSUM",
        targets_file="t.txt",
        targets_gene_file=None,
        mut_up=0,
        params_file="p.json",
        vcf_file="v.vcf",
    )
    assert "--allow_tf32" in build_ism_snp_cmd(args, "m.pth", "out").split()
    args.allow_tf32 = False
    assert "--allow_tf32" not in build_ism_snp_cmd(args, "m.pth", "out").split()
    args.allow_tf32 = True
    args.mix_dtype = "bfloat16"
    assert "--allow_tf32" not in build_ism_snp_cmd(args, "m.pth", "out").split()


def test_ism_snp_folds_passes_delta_hydra():
    import argparse
    from baskerville.scripts.hound_ism_snp_folds import build_ism_snp_cmd

    args = argparse.Namespace(
        mut_down=0,
        genome_fasta="g.fa",
        genes_gtf=None,
        head=0,
        mut_len=128,
        mix_dtype="float32",
        allow_tf32=False,
        delta_hydra=True,
        delta_batch_size=8,
        compile=False,
        rc=False,
        shifts="-1,0,1",
        snp_stats="logSUM",
        targets_file="t.txt",
        targets_gene_file=None,
        mut_up=0,
        params_file="p.json",
        vcf_file="v.vcf",
    )
    cmd = build_ism_snp_cmd(args, "m.pth", "out").split()
    assert "--shifts=-1,0,1" in cmd
    assert "--delta_hydra" in cmd
    assert cmd[cmd.index("--delta_batch_size") + 1] == "8"
    args.delta_batch_size = 4
    assert "--delta_batch_size" not in build_ism_snp_cmd(args, "m.pth", "out").split()
    args.delta_hydra = False
    assert "--delta_hydra" not in build_ism_snp_cmd(args, "m.pth", "out").split()


def test_ism_snp_delta_hydra_cli_parity(tmp_path):
    """hound_ism_snp --delta_hydra matches strict IEEE FP32 on a Hydra model."""
    import json
    import torch
    from baskerville import layers, seqnn

    test_dir = str(pathlib.Path(__file__).parent)
    params = json.loads(pathlib.Path(f"{test_dir}/data/params_sc3.json").read_text())
    params["model"]["trunk"].append(
        dict(
            name="HydraTower",
            channels=32,
            repeat=1,
            d_state=1,
            headdim=8,
            chunk_size=16,
        )
    )
    torch.manual_seed(0)
    model = seqnn.SeqNN(params["model"])
    with torch.no_grad():
        for m in model.model.modules():
            if isinstance(m, layers.Hydra):
                m.A_log.uniform_(-1.0, 1.0)
    params_file = tmp_path / "params.json"
    params_file.write_text(json.dumps(params))
    model_file = tmp_path / "model.pth"
    torch.save(model.model.state_dict(), model_file)

    scores = {}
    for label, extra in [
        ("ref", []),
        ("delta", ["--delta_hydra", "--delta_batch_size", "3"]),
    ]:
        out_dir = tmp_path / label
        hound_ism_snp.main(
            [
                "-f",
                f"{test_dir}/data/sc3.fa.gz",
                "-t",
                f"{test_dir}/data/targets_sc3_me.txt",
                "-o",
                str(out_dir),
                "-l",
                "3",
                "--stats",
                "logSUM,logD2",
                "--rc",
                *extra,
                str(params_file),
                str(model_file),
                f"{test_dir}/data/sc3_snps.vcf",
            ]
        )
        with h5py.File(out_dir / "scores.h5", "r") as h5f:
            scores[label] = {
                f"{grp}/{stat}": h5f[f"{grp}/{stat}"][:]
                for grp in ("ref", "alt")
                for stat in ("cov/logSUM", "cov/logD2")
            }
    for key in scores["ref"]:
        np.testing.assert_allclose(
            scores["delta"][key], scores["ref"][key], atol=1e-3, rtol=1e-3
        )
