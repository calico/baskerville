import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from baskerville.dataset import untransform_preds
from baskerville.gene_eval import GeneCoverage, _write_reports
from baskerville.scripts import hound_eval

TESTS_DIR = Path(__file__).parent
DATA_DIR = TESTS_DIR / "data"


@pytest.mark.skipif(
    shutil.which("bedtools") is None,
    reason="bedtools binary not installed (required by pybedtools .intersect())",
)
def test_hound_eval_gtf_smoke(model_cov_with_gene_data_dir, data_gene_dir):
    """Smoke test for hound_eval -g using yeast test data."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        cmd = [
            f"{model_cov_with_gene_data_dir}/params.json",
            f"{model_cov_with_gene_data_dir}/model_best.pth",
            data_gene_dir,
            "-g",
            str(DATA_DIR / "sc3_genes.gtf"),
            "-o",
            tmp_dir,
            "--split",
            "test",
        ]
        hound_eval.main(cmd)

        # Check expected output files exist
        out_path = Path(tmp_dir)
        assert (out_path / "acc.txt").exists()
        assert (out_path / "genes.bed").exists()
        assert (out_path / "acc_covgene.txt").exists()
        assert (out_path / "covgene_metrics.tsv").exists()
        assert (out_path / "covgene_preds.tsv.gz").exists()
        assert (out_path / "covgene_targets.tsv.gz").exists()


needs_bedtools = pytest.mark.skipif(
    shutil.which("bedtools") is None, reason="requires bedtools"
)
META = pd.DataFrame(
    {
        "identifier": ["exp", "constant"],
        "gene": [1, 1],
        "description": ["RNA a", "RNA b"],
        "sum_stat": ["sum_sqrt", "sum_sqrt"],
    }
)


def _scorer(tmp_path, bed, gtf, shards, span=False, meta=META):
    """GeneCoverage over 16 bp windows of four 4 bp bins."""
    (tmp_path / "sequences.bed").write_text(bed)
    (tmp_path / "genes.gtf").write_text(gtf)

    class Data(SimpleNamespace):
        def __len__(self):
            return 2

    data = Data(
        data_dir=tmp_path,
        split_label="*",
        zarr_files=[str(tmp_path / f"{shard}.zarr") for shard in shards],
        target_length=4,
        pool_width=4,
        data_crop_bp=0,
        extra_crop_bp=0,
        extra_crop_bins=0,
    )
    model = SimpleNamespace(
        output_crop_bp=lambda: 0,
        model=SimpleNamespace(output_stride=4),
        untransform_fn=untransform_preds,
    )
    args = SimpleNamespace(
        out_dir=tmp_path,
        genes_gtf=str(tmp_path / "genes.gtf"),
        span=span,
        pseudo_qtl=0.5,
        seq_step=1,
    )
    return GeneCoverage(data, model, meta, args)


P = torch.tensor([[[1.01, 2, 3, 4], [1, 1, 1, 1]], [[4, 2, 1, 3], [1, 1, 1, 1]]])
Y = torch.tensor([[[3.02, 1, 2, 1], [1, 1, 1, 1]], [[3, 1, 3, 5], [1, 1, 1, 1]]])


@needs_bedtools
@pytest.mark.parametrize("span", [False, True])
def test_gene_summaries_weight_bins_by_window_coverage(tmp_path, span):
    # Overlapping windows; two exons share a bin; rows follow shard order.
    scorer = _scorer(
        tmp_path,
        "chr1\t0\t16\tfold1\nchr1\t40\t56\ttest\nchr1\t8\t24\tfold0\n",
        'chr1\tt\texon\t1\t1\t.\t+\t.\tgene_id "g";\n'
        'chr1\tt\texon\t3\t15\t.\t+\t.\tgene_id "g";\n'
        'chr1\tt\texon\t19\t20\t.\t+\t.\tgene_id "overlap1";\n'
        'chr1\tt\texon\t20\t22\t.\t+\t.\tgene_id "overlap2";\n',
        ["fold0", "fold1"],
        span,
    )
    assert scorer.metadata.group.tolist() == ["*", "*"]  # dataset.target_groups
    for row in (0, 1):
        scorer.update(row, P[row : row + 1], Y[row : row + 1])

    # Gene bins: window 8-24 bins 0-1 and window 0-16 bins 0-3, once each,
    # weighted by 1/(windows covering the bin's exon bases).
    weights = np.array([0.5, 0.5, 1, 1, 0.5, 0.5])

    def reference(v):
        pieces = [v[0, :, :2], v[1]]
        return untransform_preds(torch.cat(pieces, dim=-1).numpy(), META)

    def moments(a, b):
        a, b = a - np.average(a, weights=weights), b - np.average(b, weights=weights)
        return [np.average(x * z, weights=weights) for x, z in ((a, a), (b, b), (a, b))]

    pred, target = reference(P), reference(Y)
    assert scorer.ids == ["g"]
    var_p, var_y, cov = moments(np.log2(pred[0] + 1), np.log2(target[0] + 1))
    target_mean = np.average(target, axis=1, weights=weights)
    expected = [
        np.average(pred, axis=1, weights=weights),
        target_mean,
        [cov / np.sqrt(var_p * var_y), np.nan],
        [moments(target[i], target[i])[0] for i in range(2)],
    ]
    np.testing.assert_allclose([v[0] for v in scorer.summaries()], expected, rtol=1e-6)
    scorer.finish()
    table = pd.read_csv(tmp_path / "covgene_targets.tsv.gz", sep="\t", index_col=0)
    np.testing.assert_allclose(table.iloc[0], np.log2(2 * target_mean + 1), atol=0.0005)


@needs_bedtools
def test_window_without_exon_bases_leaves_summaries_unchanged(tmp_path):
    # Exons at bases 101 and 113. Window 114-130 covers the center (114) of the
    # bin holding base 113 but no exon base. Numeric chromosome, numbered shards.
    gtf = (
        '1\tt\texon\t102\t102\t.\t+\t.\tgene_id "h";\n'
        '1\tt\texon\t114\t114\t.\t+\t.\tgene_id "h";\n'
    )
    summaries = []
    for extra in ("1\t300\t316", "1\t114\t130"):
        bed = f"1\t100\t116\ttrain\n{extra}\ttrain\n"
        scorer = _scorer(tmp_path, bed, gtf, ["train2", "train3"])
        for row in (0, 1):
            scorer.update(row, P[row : row + 1], Y[row : row + 1])
        assert list(scorer.overlaps) == [0]
        summaries.append(scorer.summaries())
    for alone, beside in zip(*summaries):
        np.testing.assert_array_equal(alone, beside)


@needs_bedtools
@pytest.mark.parametrize("use_assay", [True, False])
def test_protocol_quantification(tmp_path, use_assay):
    # The windows share two bins. The two plus promoters also share two bins.
    meta = pd.DataFrame(
        {
            "identifier": ["CAGE-", "RNA", "RNA3", "CAGE+"],
            "strand_pair": [3, 1, 2, 0],
            "description": ["CAGE:x", "RNA:y", "RNA3:z", "CAGE:x"],
            "sum_stat": "sum",
        }
    )
    if use_assay:
        meta["assay"] = ["cage", "RNA", "rna3", "cage"]
    else:
        meta["gene"] = 1
    scorer = _scorer(
        tmp_path,
        "chr1\t0\t16\ttest\nchr1\t8\t24\ttest\n",
        'chr1\tt\ttranscript\t5\t16\t.\t+\t.\tgene_id "a";\n'
        'chr1\tt\ttranscript\t9\t16\t.\t+\t.\tgene_id "a";\n'
        'chr1\tt\texon\t5\t16\t.\t+\t.\tgene_id "a";\n'
        'chr1\tt\ttranscript\t1\t17\t.\t-\t.\tgene_id "b";\n'
        'chr1\tt\texon\t1\t17\t.\t-\t.\tgene_id "b";\n'
        'chr1\tt\texon\t21\t100\t.\t+\t.\tgene_id "c";\n',
        ["test"],
        meta=meta,
    )
    y = torch.tensor([[1, 2, 4, 8], [4, 8, 16, 32]])[:, None].repeat(1, 4, 1)
    y[:, 0] *= 10
    scorer.update(0, 2 * y, y)
    p, t, _, var = scorer.summaries()
    assert scorer.ids == ["a", "b", "c"]
    expected = np.array([[14 / 3, 14, 15], [31 / 5, 31, 560], [32, 32, np.nan]])
    np.testing.assert_allclose(t, expected)
    np.testing.assert_allclose(p, 2 * expected)
    assert var[1, 2] == pytest.approx(np.var([80, 160, 320]))
    scorer.finish()
    saved = pd.read_csv(tmp_path / "covgene_targets.tsv.gz", sep="\t", index_col=0)
    assert saved.columns.tolist() == ["RNA", "RNA3", "CAGE+"]
    np.testing.assert_allclose(
        saved, np.log2(expected + np.nanmedian(expected, axis=0) + 1), atol=5e-4
    )
    acc = pd.read_csv(tmp_path / "acc_covgene.txt", sep="\t")
    np.testing.assert_allclose(acc.pearsonr.iloc[2], 1)
    assert (tmp_path / "tss.bed").exists()


@needs_bedtools
def test_cage_only_uses_promoters_even_in_span_mode(tmp_path):
    meta = META.assign(assay="CAGE", sum_stat="sum")
    bed = "chr1\t0\t16\ttest\nchr1\t16\t32\ttest\n"
    gtf = 'chr1\tt\texon\t13\t32\t.\t+\t.\tgene_id "g";'
    with pytest.raises(ValueError, match="transcript_id"):
        _scorer(tmp_path, bed, gtf, ["test"], meta=meta)
    scorer = _scorer(
        tmp_path, bed, gtf + ' transcript_id "t";\n', ["test"], span=True, meta=meta
    )
    scorer.update(0, P, Y)
    p, t, *_ = scorer.summaries()
    # TSS at 12 bp. The right flanking bin lies in the second window.
    np.testing.assert_allclose(p, [[3 + 4 + 4, 3]])
    np.testing.assert_allclose(t, [[2 + 1 + 3, 3]])


def test_mixed_group_normalizes_only_shared_genes(tmp_path):
    meta = META.assign(group="mixed", assay=["RNA", "CAGE"])
    y = np.array([[1, 3], [3, 1], [7, np.nan], [np.nan, 15]])
    _write_reports(tmp_path, None, meta, list("abcd"), y.copy(), y.copy(), y, y)
    raw = pd.read_table(tmp_path / "covgene_targets.tsv.gz", index_col=0)
    norm = pd.read_table(tmp_path / "covgene_targets_norm.tsv.gz", index_col=0)
    np.testing.assert_allclose(raw, np.log2(1 + y))
    np.testing.assert_allclose(norm.iloc[:2], [[1, 2], [2, 1]])
    assert norm.iloc[2:].isna().all().all()
    metrics = pd.read_table(tmp_path / "covgene_metrics.tsv")
    assert metrics.mixed_r.iloc[2:].isna().all()


def test_cage_within_skips_flat_prediction_in_high_variance_genes(tmp_path):
    meta = META.assign(group="cage", assay="CAGE")
    y = np.arange(10.0)[:, None] * [[1, 2]]
    # Both top-variance genes qualify. The last prediction is flat in one track.
    within = np.zeros_like(y)
    within[-2:] = [[0.8, 0.8], [np.nan, 0.4]]
    _write_reports(tmp_path, None, meta, range(10), y.copy(), y.copy(), within, y)
    acc = pd.read_table(tmp_path / "acc_covgene.txt")
    np.testing.assert_allclose(acc.pearsonr_gene, [0.8, 0.6])
