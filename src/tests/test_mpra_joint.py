"""Tests for the MPRA head and task="mpra" routing (joint MPRA + genomic models)."""

import copy

import pytest
import torch

from baskerville.seqnn import SeqNN

GENOMIC_LEN = 1024
MPRA_LEN = 150

BASE_PARAMS = {
    "seq_length": GENOMIC_LEN,
    "act_func": "gelu",
    "norm_type": "batch",
    "trunk": [
        {"name": "ConvDNA", "in_channels": 4, "out_channels": 16, "kernel_size": 7},
        {
            "name": "ConvTower",
            "in_channels": 16,
            "out_channels": 32,
            "divisible_by": 8,
            "kernel_size": 5,
            "pool_size": 2,
            "repeat": 3,
            "residual": True,
        },
        {"name": "ConvBlock", "in_channels": 32, "out_channels": 32, "kernel_size": 3},
    ],
    "head": {"name": "Final", "in_channels": 32, "num_targets": 6},
}

MPRA_HEAD = {
    "attach_after": 1,
    "seq_length": MPRA_LEN,
    "name": "FinalMPRA",
    "in_channels": 32,
    "conv_channels": [32, 32],
    "num_targets": 1,
}


def make_model(mpra=True, **mpra_overrides):
    params = copy.deepcopy(BASE_PARAMS)
    if mpra:
        params["mpra_head"] = {**MPRA_HEAD, **mpra_overrides}
    model = SeqNN(params)
    model.set_device("cpu")
    model.model.eval()
    return model


def one_hot(batch, length, seed=0):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, 4, (batch, length), generator=g)
    return torch.nn.functional.one_hot(idx, 4).permute(0, 2, 1).float()


def test_no_mpra_head_is_unchanged():
    """A model without mpra_head has no extra modules and the same parameters."""
    plain = make_model(mpra=False)
    joint = make_model(mpra=True)
    assert plain.model.mpra_head is None
    plain_keys = set(plain.model.state_dict())
    joint_keys = set(joint.model.state_dict())
    assert plain_keys < joint_keys
    assert {k.split(".")[0] for k in joint_keys - plain_keys} == {"mpra_head"}


def test_mpra_forward_shape_and_routing():
    model = make_model()
    out = model.model(one_hot(3, MPRA_LEN), task="mpra")
    assert out.has_mpra and not out.has_coverage
    assert out.mpra.shape == (3, 1, 1)

    out = model.model(one_hot(2, GENOMIC_LEN), task="genomic")
    assert out.has_coverage and not out.has_mpra
    assert out.coverage.shape == (2, 6, GENOMIC_LEN // 8)


def test_mpra_branch_skips_later_blocks():
    """Changing a block after attach_after must not change MPRA predictions."""
    model = make_model()
    x = one_hot(2, MPRA_LEN)
    before = model.model(x, task="mpra").mpra.clone()
    with torch.no_grad():
        for p in model.model.trunk[2].parameters():
            p.add_(1.0)
    after = model.model(x, task="mpra").mpra
    assert torch.equal(before, after)


def test_rc_ensemble_averages_mpra_unflipped():
    model = make_model()
    x = one_hot(4, MPRA_LEN)
    fwd = model.model(x, task="mpra").mpra
    rc = model.model(torch.flip(x, [1, 2]), task="mpra").mpra
    model.ensemble_rc = True
    avg = model(x, task="mpra").mpra
    assert torch.allclose(avg, (fwd + rc) / 2, atol=1e-5)


def test_task_errors():
    with pytest.raises(ValueError, match="requires an mpra_head"):
        make_model(mpra=False).model(one_hot(1, MPRA_LEN), task="mpra")
    with pytest.raises(ValueError, match="Unknown task"):
        make_model().model(one_hot(1, MPRA_LEN), task="protein")
    with pytest.raises(ValueError, match="not a trunk block index"):
        make_model(attach_after=5)


def test_attach_after_length_dependent_block_rejected():
    params = copy.deepcopy(BASE_PARAMS)
    params["trunk"][2] = {
        "name": "TransformerBlock",
        "channels": 32,
        "heads": 2,
        "pos_embed": "rope",
    }
    params["mpra_head"] = {**MPRA_HEAD, "attach_after": 2}
    with pytest.raises(ValueError, match="depends on the input length"):
        SeqNN(params)


def test_trunk_only_restore_skips_mpra_head(tmp_path):
    src = make_model()
    path = tmp_path / "joint.pth"
    torch.save(src.model.state_dict(), path)
    dst = make_model()
    before = {k: v.clone() for k, v in dst.model.mpra_head.state_dict().items()}
    dst.restore(str(path), trunk_only=True)
    for k, v in dst.model.mpra_head.state_dict().items():
        assert torch.equal(v, before[k])
