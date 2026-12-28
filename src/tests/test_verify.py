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


def test_remap_legacy_heads():
    sd = {"trunk.0.w": 1, "heads.0.0.weight": 2, "heads.1.0.bias": 3}
    out = V.remap_legacy_heads(sd)
    assert set(out) == {"trunk.0.w", "heads_cov.0.0.weight", "heads_cov.1.0.bias"}
    already_cov = {"heads_cov.0.0.weight": 2}
    assert V.remap_legacy_heads(already_cov) is already_cov
    already_gene = {"heads_gene.0.0.weight": 2, "heads.0.0.weight": 3}
    assert V.remap_legacy_heads(already_gene) is already_gene


def test_run_forward_forwards_model_di(tmp_path):
    import json
    from baskerville.seqnn import SeqNN

    params = {
        "model": {
            "seq_length": 64,
            "act_func": "silu",
            "model_di": 2,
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
    params_file = tmp_path / "params.json"
    params_file.write_text(json.dumps(params))

    snn = SeqNN(params["model"])
    V.fill_synthetic_weights(snn.model)
    sd = snn.model.state_dict()
    for k, v in sd.items():
        if k.endswith("running_mean") and v.ndim == 2:
            v[0] = 0.0
            v[2] = 5.0
    ckpt = tmp_path / "model.pth"
    torch.save(sd, ckpt)

    got = V.run_forward(params_file, ckpt, "mouse")
    x = torch.from_numpy(V.synthetic_one_hot(64))[None]
    snn.model.load_state_dict(sd, strict=True)
    snn.model.eval()
    with torch.no_grad():
        want_di2 = snn.model(x, 0, di=2).coverage[0].float().numpy()
        want_di0 = snn.model(x, 0, di=0).coverage[0].float().numpy()
    np.testing.assert_allclose(got, want_di2, rtol=1e-6, atol=1e-6)
    assert not np.allclose(got, want_di0)
