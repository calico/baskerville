"""Published-model regression guard + core verification machinery.

``test_published_forward`` is the every-PR guard: for each published config it
runs a full deterministic forward and compares a compact fingerprint against the
committed reference. It auto-detects downloaded weights (using them when
present, otherwise a deterministic synthetic-weights forward), so the published
architecture is exercised without the multi-hundred-MB checkpoints. It skips
only Hydra architectures, which it verifies on CUDA, on hosts without a GPU. On
a GPU, run it in its own session (pytest -m slow src/tests/test_verify.py): the
forward sets TRITON_F32_DEFAULT=ieee, which only reaches Triton kernels compiled
after it.
"""

import numpy as np
import pytest
import torch

from baskerville import verification as V


@pytest.mark.slow
@pytest.mark.parametrize("family", V.FAMILIES)
@pytest.mark.parametrize("species", V.SPECIES)
def test_published_forward(family, species):
    if not V.params_path(family, species).exists():
        pytest.fail(
            f"missing pinned reference for {family}/{species}; "
            f"run hound_verify --generate"
        )
    if V.needs_cuda(V.params_path(family, species)) and not torch.cuda.is_available():
        pytest.skip(f"{family} is verified on CUDA (Triton scan kernels)")
    fold, res = V.verify(family, species)
    assert res.shape_ok, (
        f"{family}/{species}: output shape {res.cur_shape} != reference {res.ref_shape}"
    )
    assert res.passed, (
        f"{family}/{species} (fold={fold}): r={res.r:.6f} "
        f"rmse_rel={res.rmse_rel:.3e} -- a code change likely regressed this "
        f"published architecture's forward numerics."
    )


def test_synthetic_weights_are_reproducible():
    """Layer A references are only valid if synthetic weights are identical
    across machines/torch versions -- this is the guarantee that lets the
    guard run in CI without trained checkpoints."""

    def tiny():
        return torch.nn.Sequential(
            torch.nn.Conv1d(4, 8, 3, padding=1),
            torch.nn.BatchNorm1d(8),
            torch.nn.Flatten(),
            torch.nn.Linear(8 * 16, 5),
        )

    a, b = tiny(), tiny()
    V.fill_synthetic_weights(a)
    V.fill_synthetic_weights(b)
    sa, sb = a.state_dict(), b.state_dict()
    assert sa.keys() == sb.keys()
    for k in sa:
        torch.testing.assert_close(sa[k], sb[k])
        assert torch.isfinite(sa[k]).all(), k


def test_compare_catches_regressions_r_alone_would_miss(tmp_path):
    """The reference round-trips, identical output passes, and -- crucially --
    a uniform affine drift is caught by the rmse gate even though Pearson r
    (scale/shift invariant) stays above its threshold."""
    out = np.random.default_rng(0).standard_normal((64, 96)).astype(np.float32)
    path = tmp_path / "ref.npz"
    V.save_fingerprint(
        path, V.fingerprint(out), V.make_meta("borzoi", "human", None, "synthetic", out)
    )
    ref = V.load_fingerprint(path)

    identical = V.compare(ref, out)
    assert identical.passed and identical.r >= 0.999999
    assert identical.rmse_rel == 0.0

    drifted = V.compare(ref, out * 1.01)
    assert drifted.r >= V.R_THRESHOLD, "sanity: r alone does not catch this"
    assert not drifted.passed, "rmse gate must catch the affine drift"

    mismatched = V.compare(ref, out[:, :-1])
    assert not mismatched.passed and not mismatched.shape_ok


def test_head_index_exact_and_species_suffix(tmp_path):
    import json

    joint = tmp_path / "params.json"
    heads = {f"head_{i}_{sp}": {} for i, sp in enumerate(["human", "mouse", "rat"])}
    joint.write_text(json.dumps({"model": heads}))
    assert V.head_index(joint, "human") == 0
    assert V.head_index(joint, "mouse") == 1
    single = tmp_path / "params_single.json"
    single.write_text(json.dumps({"model": {"head_human": {}}}))
    assert V.head_index(single, "human") == 0
    with pytest.raises(ValueError):
        V.head_index(joint, "dog")
    ambiguous = tmp_path / "params_ambiguous.json"
    ambiguous.write_text(
        json.dumps({"model": {"head_0_human": {}, "head_1_human": {}}})
    )
    with pytest.raises(ValueError):
        V.head_index(ambiguous, "human")
    non_numbered = tmp_path / "params_non_numbered.json"
    non_numbered.write_text(json.dumps({"model": {"head_non_human": {}}}))
    with pytest.raises(ValueError):
        V.head_index(non_numbered, "human")


def _tiny_sp_params(**overrides):
    params = {
        "model": {
            "seq_length": 64,
            "act_func": "silu",
            "trunk": [
                {
                    "name": "ConvDNA",
                    "out_channels": 8,
                    "kernel_size": 3,
                    "pool_size": 2,
                },
                {
                    "name": "ConvTower",
                    "in_channels": 8,
                    "out_channels": 8,
                    "kernel_size": 3,
                    "divisible_by": 4,
                    "norm_type": "batch_sp_v2",
                    "pool_size": 2,
                    "repeat": 1,
                    "num_species": 3,
                },
            ],
            "head_0_mouse": {
                "name": "Final",
                "in_channels": 8,
                "num_targets": 2,
                "act_func": "silu",
            },
        }
    }
    for section, values in overrides.items():
        params.setdefault(section, {}).update(values)
    return params


def test_run_forward_legacy_heads(tmp_path):
    import json
    from baskerville.seqnn import SeqNN

    params = _tiny_sp_params()
    params_file = tmp_path / "params.json"
    params_file.write_text(json.dumps(params))

    snn = SeqNN(params["model"])
    snn.set_device("cpu")
    V.fill_synthetic_weights(snn.model)
    sd = snn.model.state_dict()
    modern_ckpt = tmp_path / "modern.pth"
    torch.save(sd, modern_ckpt)

    legacy_sd = {
        (k.replace("heads_cov.", "heads.", 1) if k.startswith("heads_cov.") else k): v
        for k, v in sd.items()
    }
    assert any(k.startswith("heads.") for k in legacy_sd)
    legacy_ckpt = tmp_path / "legacy.pth"
    torch.save(legacy_sd, legacy_ckpt)

    with pytest.raises(RuntimeError):
        V.run_forward(params_file, legacy_ckpt, "mouse", allow_legacy=False)

    want = V.run_forward(params_file, modern_ckpt, "mouse")
    got = V.run_forward(params_file, legacy_ckpt, "mouse", allow_legacy=True)
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


def test_run_forward_forwards_model_di_and_ignores_pretrained(tmp_path):
    import json
    from baskerville.seqnn import SeqNN

    stale_pretrained = str(tmp_path / "missing_pretrained.pth")
    base_params = _tiny_sp_params(model={"pretrained_model": stale_pretrained})
    snn = SeqNN(
        {k: v for k, v in base_params["model"].items() if k != "pretrained_model"}
    )
    snn.set_device("cpu")
    V.fill_synthetic_weights(snn.model)
    sd = snn.model.state_dict()
    for k, v in sd.items():
        if k.endswith("running_mean") and v.ndim == 2:
            v[0] = 0.0
            v[1] = 3.0
            v[2] = 5.0
    ckpt = tmp_path / "model.pth"
    torch.save(sd, ckpt)

    x = torch.from_numpy(V.synthetic_one_hot(64))[None]
    snn.model.load_state_dict(sd, strict=True)
    snn.model.eval()
    with torch.no_grad():
        want = {
            di: snn.model(x, 0, di=di).coverage[0].float().numpy() for di in (0, 1, 2)
        }
    assert not np.allclose(want[2], want[0])
    assert not np.allclose(want[2], want[1])

    # model.model_di (also verifies stale pretrained_model is stripped)
    p_model_di = tmp_path / "params_model_di.json"
    p_model_di.write_text(
        json.dumps(
            _tiny_sp_params(model={"model_di": 2, "pretrained_model": stale_pretrained})
        )
    )
    got_model_di = V.run_forward(p_model_di, ckpt, "mouse")
    np.testing.assert_allclose(got_model_di, want[2], rtol=1e-6, atol=1e-6)

    # train.model_di fallback (matches hound_eval)
    p_train_di = tmp_path / "params_train_di.json"
    p_train_di.write_text(
        json.dumps(
            _tiny_sp_params(
                model={"pretrained_model": stale_pretrained}, train={"model_di": 2}
            )
        )
    )
    got_train_di = V.run_forward(p_train_di, ckpt, "mouse")
    np.testing.assert_allclose(got_train_di, want[2], rtol=1e-6, atol=1e-6)

    # model.model_di takes precedence over train.model_di
    p_both = tmp_path / "params_both.json"
    p_both.write_text(
        json.dumps(_tiny_sp_params(model={"model_di": 1}, train={"model_di": 2}))
    )
    got_both = V.run_forward(p_both, ckpt, "mouse")
    np.testing.assert_allclose(got_both, want[1], rtol=1e-6, atol=1e-6)


def test_run_forward_cuda_uses_strict_ieee_and_restores(monkeypatch, tmp_path):
    import json
    import os
    from pathlib import Path
    from baskerville import hardware, seqnn

    params_file = tmp_path / "params.json"
    params_file.write_text(json.dumps(_tiny_sp_params()))
    base_cache = tmp_path / "triton"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(base_cache))
    monkeypatch.delenv("TRITON_F32_DEFAULT", raising=False)
    hardware.configure_float32_precision(strict_ieee=False)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(base_cache))
    monkeypatch.delenv("TRITON_F32_DEFAULT", raising=False)

    monkeypatch.setattr(V, "needs_cuda", lambda _: True)
    seen = {}

    class _FakeOut:
        coverage = torch.zeros((1, 2, 16), dtype=torch.float32)

    class _FakeModel(torch.nn.Module):
        def to(self, device):
            return self

        def forward(self, x, head_i, di=None):
            seen["cudnn_tf32"] = torch.backends.cudnn.allow_tf32
            seen["matmul_tf32"] = torch.backends.cuda.matmul.allow_tf32
            seen["matmul_prec"] = torch.get_float32_matmul_precision()
            seen["triton_default"] = os.environ.get("TRITON_F32_DEFAULT")
            seen["triton_cache"] = Path(os.environ["TRITON_CACHE_DIR"])
            return _FakeOut()

    class _FakeSeqNN:
        def __init__(self, params):
            self.seq_length = 64
            self.model = _FakeModel()

        def set_device(self, device):
            self.device = device

    monkeypatch.setattr(seqnn, "SeqNN", _FakeSeqNN)
    monkeypatch.setattr(V, "fill_synthetic_weights", lambda m: None)
    monkeypatch.setattr(torch.Tensor, "to", lambda self, device: self)

    V.run_forward(params_file, None, "mouse")

    assert seen == {
        "cudnn_tf32": False,
        "matmul_tf32": False,
        "matmul_prec": "highest",
        "triton_default": "ieee",
        "triton_cache": base_cache / "ieee",
    }
    assert torch.backends.cudnn.allow_tf32 is True
    assert torch.backends.cuda.matmul.allow_tf32 is True
    assert torch.get_float32_matmul_precision() == "high"
    assert "TRITON_F32_DEFAULT" not in os.environ
    assert Path(os.environ["TRITON_CACHE_DIR"]) == base_cache


def test_mastiff_release_targets_and_params_consistency():
    """All 16 released Mastiff heads match their target tables and schemas."""
    import json
    import pandas as pd
    from natsort import natsorted
    from baskerville import dataset

    rel = V.releases_dir("mastiff")
    expected_cols = [
        "identifier",
        "source",
        "assay",
        "clip",
        "scale",
        "sum_stat",
        "strand_pair",
        "description",
    ]
    specs = [
        ("params.json", None),
        ("params_junction.json", "targets_human_junction.txt"),
    ]
    for params_name, fixed_targets in specs:
        params = json.loads((rel / params_name).read_text())
        assert "pretrained_model" not in params["model"]
        for key in ("augment_rc", "augment_shift", "augment_crop"):
            assert key in params["train"]
            assert key not in params["model"]
        heads = natsorted(k for k in params["model"] if k.startswith("head_"))
        for head_key in heads:
            species = head_key.split("_", 2)[2]
            tpath = rel / (fixed_targets or f"targets_{species}.txt")
            df = pd.read_csv(tpath, sep="\t", index_col=0)
            assert list(df.columns) == expected_cols, tpath.name
            assert len(df) == params["model"][head_key]["num_targets"], tpath.name
            pair = dataset.strand_pair_indices(df)
            assert pair.shape == (len(df),)
            assert np.array_equal(pair[pair], np.arange(len(df))), tpath.name
