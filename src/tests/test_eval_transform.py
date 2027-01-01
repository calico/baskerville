"""Evaluation transforms (hound_eval --avg_pool --untransform --log1p_squashed) against a
reference copy of the transform order in Mastiff's original evaluation."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from baskerville.dataset import untransform_preds, untransform_preds_borzoi
from baskerville.seqnn import SeqNN, _EvalTransform, _stepped_f16
from baskerville.types import BatchData, ModelOutput


class _TinyCovDataset(torch.utils.data.Dataset):
    """Minimal coverage dataset for exercising SeqNN.eval's transform wiring."""

    def __init__(self, seqs, targets, sum_stats):
        self.seqs = seqs
        self.targets = targets
        self.has_coverage = True
        self.has_genes = False
        self.num_targets = targets.shape[1]
        self.target_length = targets.shape[2]
        self.targets_df = _targets(sum_stats)
        self.target_hist = np.ones((self.num_targets, 8), dtype=np.int64)

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        return BatchData(sequence=self.seqs[idx], coverage_targets=self.targets[idx])


class _TinyEvalModel:
    """Minimal SeqNN stand-in that returns fixed coverage predictions."""

    def __init__(self, preds):
        self.preds = preds
        self.model = torch.nn.Module()
        self.model.heads_cov = object()
        self.model.heads_gene = None
        self.device = "cpu"
        self.mix_dtype = torch.float32
        self.output_slice = None
        self.untransform_fn = untransform_preds
        self._seen = 0

    def __call__(self, x, hi=0, **_kw):
        b = x.shape[0]
        out = self.preds[self._seen : self._seen + b]
        self._seen += b
        return ModelOutput(coverage=out)


def _targets(sum_stats, clip_soft=None):
    df = pd.DataFrame({"sum_stat": sum_stats})
    if clip_soft is not None:
        df["clip_soft"] = clip_soft
    return df


def _old_transform(x, sum_stats, avg_pool=None, clip_soft=None, log1p=True):
    """Reference copy of the original transform order."""
    if avg_pool:
        b, t, length = x.shape
        x = x.reshape(b, t, length // avg_pool, avg_pool).mean(-1)
    sqrt = torch.tensor(["_sqrt" in s for s in sum_stats])[None, :, None]
    exp75 = torch.tensor(["_exp75" in s for s in sum_stats])[None, :, None]
    if clip_soft is not None:
        cs = torch.tensor(clip_soft, dtype=torch.float32)[None, :, None]
        x = torch.where(x > cs, cs - 1 + (x - cs + 1) ** 2, x)
    x = torch.where(sqrt, -1 + (x + 1) ** 2, x)
    x = torch.where(exp75, -1 + (x + 1) ** (4 / 3), x)
    if log1p:
        x = torch.where(sqrt | exp75, torch.log2(x + 1), x)
    return x


def test_matches_original_transform_order():
    sum_stats = ["sum_sqrt", "sum_exp75", "mean", "sum"]
    x = torch.rand(2, 4, 8) * 5
    tf = _EvalTransform(
        _targets(sum_stats),
        avg_pool=2,
        untransform_fn=untransform_preds,
        log1p_squashed=True,
    )
    torch.testing.assert_close(tf(x), _old_transform(x, sum_stats, avg_pool=2))


def test_clip_soft_and_untouched_linear_tracks():
    sum_stats = ["sum_sqrt", "mean"]
    clip_soft = [2.0, np.nan]
    x = torch.tensor([[[1.0, 3.0], [1.0, 3.0]]])
    tf = _EvalTransform(
        _targets(sum_stats, clip_soft), untransform_fn=untransform_preds
    )
    out = tf(x)
    # sqrt track: soft-clip unsquash of 3 (> 2) then sqrt unsquash
    cs = 2 - 1 + (3 - 2 + 1) ** 2  # 5
    assert out[0, 0].tolist() == pytest.approx([(1 + 1) ** 2 - 1, (cs + 1) ** 2 - 1])
    # linear track: NaN clip_soft never triggers, no sqrt
    assert out[0, 1].tolist() == [1.0, 3.0]


def test_negative_linear_tracks_stay_finite_and_missing_sum_stat_errors():
    df = _targets(["sum_sqrt", "mean"])
    x = torch.tensor([[[1.0, 2.0], [-5.0, -2.0]]])
    tf = _EvalTransform(df, untransform_fn=untransform_preds, log1p_squashed=True)
    out = tf(x)
    assert torch.isfinite(out).all()
    assert out[0, 1].tolist() == [-5.0, -2.0]

    no_stat = pd.DataFrame({"identifier": ["t0"]})
    with pytest.raises(ValueError, match="sum_stat"):
        _EvalTransform(no_stat, untransform_fn=untransform_preds)
    with pytest.raises(ValueError, match="sum_stat"):
        _EvalTransform(no_stat, log1p_squashed=True)


def test_pool_only_and_identity():
    x = torch.arange(8.0).reshape(1, 1, 8)
    # avg_pool alone must not require a sum_stat column
    tf = _EvalTransform(pd.DataFrame({"identifier": ["t0"]}), avg_pool=4)
    assert tf(x).tolist() == [[[1.5, 5.5]]]
    assert (
        _EvalTransform(pd.DataFrame({"identifier": ["t0"]}), avg_pool=1).avg_pool
        is None
    )


def test_untransform_supports_borzoi_convention():
    """_EvalTransform delegates to model.untransform_fn, so Borzoi's convention works on 3-D batches."""
    df = pd.DataFrame({"sum_stat": ["sum_sqrt", "mean"], "scale": [2.0, 1.0]})
    x = torch.tensor([[[2.0, 4.0], [1.0, 3.0]], [[6.0, 8.0], [2.0, 4.0]]])
    tf = _EvalTransform(df, untransform_fn=untransform_preds_borzoi)
    got = tf(x)
    want = torch.stack(
        [untransform_preds_borzoi(x[b], df, unscale=False) for b in range(x.shape[0])]
    )
    torch.testing.assert_close(got, want)


@pytest.mark.parametrize("avg_pool", [0, -2, 3])
def test_avg_pool_must_divide_target_length(avg_pool):
    model = SimpleNamespace(untransform_fn=untransform_preds)
    with pytest.raises(ValueError, match="positive divisor"):
        SeqNN.eval(model, data=SimpleNamespace(target_length=8), avg_pool=avg_pool)


def test_stored_values_stay_in_float16_range():
    x = torch.tensor([[[1e6, -1e6, 3.0, 5.0]]])
    out = _stepped_f16(x, 2)
    assert out.tolist() == [[[65504.0, 3.0]]] and out.dtype == np.float16


def test_seqnn_eval_runs_transforms_after_callback_and_skips_spec():
    """SeqNN.eval passes raw predictions to coverage_callback, applies _EvalTransform
    to metrics and stored values, skips specificity, and rejects bad pool x step."""
    torch.manual_seed(0)
    sum_stats = ["sum_sqrt", "mean"]
    seqs = torch.zeros(3, 4, 16)
    preds = torch.rand(3, 2, 8) * 4
    targets = preds + torch.randn_like(preds) * 0.25
    targets = targets.clamp(min=0.0)
    data = _TinyCovDataset(seqs, targets, sum_stats)

    cb_preds = []
    model = _TinyEvalModel(preds)
    out = SeqNN.eval(
        model,
        data,
        batch_size=2,
        return_values=True,
        step=2,
        coverage_callback=lambda si, p, y: cb_preds.append(p.clone()),
        avg_pool=2,
        untransform=True,
        log1p_squashed=True,
    )
    cov = out["coverage"]
    assert cov["spec"] is None
    torch.testing.assert_close(torch.cat(cb_preds, dim=0), preds)

    tf = _EvalTransform(
        data.targets_df,
        avg_pool=2,
        untransform_fn=untransform_preds,
        log1p_squashed=True,
    )
    want_p, want_y = tf(preds), tf(targets)
    np.testing.assert_allclose(cov["preds"], _stepped_f16(want_p, 2))
    np.testing.assert_allclose(cov["targets"], _stepped_f16(want_y, 2))

    # avg_pool (2) x step (3) does not divide target_length (8)
    with pytest.raises(ValueError, match="must evenly divide"):
        SeqNN.eval(_TinyEvalModel(preds), data, return_values=True, avg_pool=2, step=3)


def test_hound_eval_forwards_train_model_di(tmp_path, monkeypatch):
    """hound_eval copies params['train']['model_di'] onto seqnn_model when not set in params['model']."""
    import json
    from baskerville.scripts import hound_eval

    params_file = tmp_path / "params.json"
    params_file.write_text(
        json.dumps({"train": {"model_di": 2}, "model": {"seq_length": 16}})
    )
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    fake_ds = SimpleNamespace(
        has_coverage=False, targets_df=pd.DataFrame(), num_targets=0
    )
    created = []

    class _FakeSeqNN:
        def __init__(self, params_model, output_slice=None):
            if "model_di" in params_model:
                self.model_di = params_model["model_di"]
            created.append(self)

        def restore(self, path):
            pass

        def eval(self, *args, **kwargs):
            return {}

    monkeypatch.setattr(hound_eval.dataset, "SeqDataset", lambda *a, **kw: fake_ds)
    monkeypatch.setattr(hound_eval.seqnn, "SeqNN", _FakeSeqNN)

    hound_eval.main(
        [
            "-o",
            str(tmp_path / "out"),
            str(params_file),
            str(tmp_path / "model.pth"),
            str(data_dir),
        ]
    )
    assert len(created) == 1
    assert created[0].model_di == 2

    # Explicit params["model"]["model_di"] = 0 (falsy) must be preserved over train fallback
    params_file_zero = tmp_path / "params_zero.json"
    params_file_zero.write_text(
        json.dumps(
            {"train": {"model_di": 2}, "model": {"seq_length": 16, "model_di": 0}}
        )
    )
    hound_eval.main(
        [
            "-o",
            str(tmp_path / "out_zero"),
            str(params_file_zero),
            str(tmp_path / "model.pth"),
            str(data_dir),
        ]
    )
    assert len(created) == 2
    assert created[1].model_di == 0


def test_spearman_uses_float32_to_avoid_float16_clipping():
    """values_dtype='float32' preserves ranking above float16 max (65504); default stays float16."""
    from scipy.stats import spearmanr

    # Squashed values whose sum_sqrt inverse equals [3, 8, 90600, 160800] vs [3, 8, 160800, 90600]
    p_vals = np.array([3.0, 8.0, 90600.0, 160800.0], dtype=np.float32)
    t_vals = np.array([3.0, 8.0, 160800.0, 90600.0], dtype=np.float32)
    preds = torch.from_numpy(np.sqrt(p_vals + 1.0) - 1.0).reshape(1, 1, 4)
    targets = torch.from_numpy(np.sqrt(t_vals + 1.0) - 1.0).reshape(1, 1, 4)
    data = _TinyCovDataset(torch.zeros(1, 4, 16), targets, ["sum_sqrt"])

    out_f32 = SeqNN.eval(
        _TinyEvalModel(preds),
        data,
        return_values=True,
        untransform=True,
        values_dtype="float32",
    )["coverage"]
    assert out_f32["preds"].dtype == np.float32
    assert out_f32["targets"].dtype == np.float32
    rho_f32 = spearmanr(
        out_f32["preds"].flatten(), out_f32["targets"].flatten()
    ).statistic
    np.testing.assert_allclose(rho_f32, 0.8, atol=1e-6)

    out_f16 = SeqNN.eval(
        _TinyEvalModel(preds),
        data,
        return_values=True,
        untransform=True,
    )["coverage"]
    assert out_f16["preds"].dtype == np.float16
    rho_f16 = spearmanr(
        out_f16["preds"].flatten(), out_f16["targets"].flatten()
    ).statistic
    np.testing.assert_allclose(rho_f16, 1.0, atol=1e-6)

    with pytest.raises(ValueError, match="values_dtype"):
        SeqNN.eval(_TinyEvalModel(preds), data, values_dtype="bfloat16")


def test_hound_eval_strips_pretrained_model(tmp_path, monkeypatch):
    """hound_eval strips model.pretrained_model before constructing SeqNN."""
    import json
    from baskerville.scripts import hound_eval

    params_file = tmp_path / "params.json"
    params_file.write_text(
        json.dumps(
            {
                "train": {},
                "model": {
                    "seq_length": 16,
                    "pretrained_model": "/nonexistent/base.pth",
                },
            }
        )
    )
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    fake_ds = SimpleNamespace(
        has_coverage=False, targets_df=pd.DataFrame(), num_targets=0
    )
    seen = []

    class _FakeSeqNN:
        def __init__(self, params_model, output_slice=None):
            seen.append(dict(params_model))

        def restore(self, path):
            pass

        def eval(self, *args, **kwargs):
            return {}

    monkeypatch.setattr(hound_eval.dataset, "SeqDataset", lambda *a, **kw: fake_ds)
    monkeypatch.setattr(hound_eval.seqnn, "SeqNN", _FakeSeqNN)

    hound_eval.main(
        [
            "-o",
            str(tmp_path / "out"),
            str(params_file),
            str(tmp_path / "model.pth"),
            str(data_dir),
        ]
    )
    assert seen and "pretrained_model" not in seen[0]
