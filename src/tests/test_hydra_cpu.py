"""Hydra's CPU path: chunk_scan_torch and GatedRMSNorm against references.

Tolerances. In float64 the scan must match the references to rounding (1e-12).
In float32 the largest error must stay below 1e-5 of the output's largest value:
float32 rounds at 6e-8, and the sums within a chunk and the state carried across
chunks grow that to the 1e-7..8e-7 measured here, which leaves a margin of more
than 10x for other BLAS builds and thread counts.
"""

import copy
import json
import os
import pathlib
import subprocess
import sys

import h5py
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from baskerville import layers
from baskerville import seqnn
from baskerville.scripts import hound_predbed


def random_scan_inputs(batch, seqlen, nheads, headdim, ngroups, dstate, seed=0):
    g = torch.Generator().manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float64)

    x = randn(batch, seqlen, nheads, headdim)
    dt = F.softplus(randn(batch, seqlen, nheads) - 2)
    A = -torch.exp(randn(nheads))
    B = 0.2 * randn(batch, seqlen, ngroups, dstate)
    C = 0.2 * randn(batch, seqlen, ngroups, dstate)
    h0 = randn(batch, nheads, headdim, dstate)
    return x, dt, A, B, C, h0


def sequential_scan(x, dt, A, B, C, h0):
    """h_t = exp(dt_t A) h_(t-1) + dt_t x_t B_t^T and y_t = h_t C_t, one step at a time."""
    heads_per_group = x.shape[2] // B.shape[2]
    B = B.repeat_interleave(heads_per_group, dim=2)
    C = C.repeat_interleave(heads_per_group, dim=2)
    h, ys = h0, []
    for t in range(x.shape[1]):
        decay = torch.exp(dt[:, t] * A)[..., None, None]
        h = decay * h + (dt[:, t, :, None] * x[:, t])[..., None] * B[:, t, :, None]
        ys.append((h @ C[:, t, :, :, None]).squeeze(-1))
    return torch.stack(ys, dim=1)


def max_rel_err(y, ref):
    return ((y.double() - ref).abs().max() / ref.abs().max()).item()


# (batch, seqlen, nheads, headdim, ngroups, dstate, chunk_size); the first has a
# partial last chunk, the second one chunk longer than the sequence
SHAPES = [
    (2, 100, 4, 8, 2, 4, 32),
    (2, 100, 4, 8, 1, 1, 128),
    (1, 600, 4, 64, 1, 1, 256),
    (1, 512, 2, 128, 1, 4, 256),
]


@pytest.mark.parametrize("shape", SHAPES)
def test_scan_matches_sequential_recurrence(shape):
    *dims, chunk_size = shape
    x, dt, A, B, C, h0 = random_scan_inputs(*dims)
    ref = sequential_scan(x, dt, A, B, C, h0)

    y64 = layers.chunk_scan_torch(x, dt, A, B, C, chunk_size, initial_states=h0)
    torch.testing.assert_close(y64, ref, rtol=1e-12, atol=1e-12)

    y32 = layers.chunk_scan_torch(
        *(t.float() for t in (x, dt, A, B, C)), chunk_size, initial_states=h0.float()
    )
    assert y32.dtype == torch.float32
    assert max_rel_err(y32, ref) < 1e-5


def test_scan_masks_before_exp():
    """Strong decay within a 256-position chunk: exp of the unmasked upper triangle
    reaches exp(+1275), so masking after exp would multiply inf by 0."""
    x, _, _, B, C, h0 = random_scan_inputs(2, 300, 2, 8, 1, 4)
    dt = torch.ones(2, 300, 2, dtype=torch.float64)
    A = torch.tensor([-1.0, -5.0], dtype=torch.float64)
    ref = sequential_scan(x, dt, A, B, C, h0)

    y64 = layers.chunk_scan_torch(x, dt, A, B, C, 256, initial_states=h0)
    assert torch.isfinite(y64).all()
    torch.testing.assert_close(y64, ref, rtol=1e-12, atol=1e-12)

    y32 = layers.chunk_scan_torch(
        *(t.float() for t in (x, dt, A, B, C)), 256, initial_states=h0.float()
    )
    assert torch.isfinite(y32).all()
    assert max_rel_err(y32, ref) < 1e-5


def test_cpu_path_ignores_autocast():
    """CPU autocast would run the scan's matmuls in bfloat16."""
    x, dt, A, B, C, h0 = (t.float() for t in random_scan_inputs(1, 300, 2, 64, 1, 4))
    norm = layers.GatedRMSNorm(64)
    y = layers.chunk_scan_torch(x, dt, A, B, C, 256, initial_states=h0)
    n = norm(x, x)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.equal(
            layers.chunk_scan_torch(x, dt, A, B, C, 256, initial_states=h0), y
        )
        assert torch.equal(norm(x, x), n)


def test_scan_dt_limit_clamps_dt():
    x, dt, A, B, C, h0 = random_scan_inputs(2, 100, 4, 8, 1, 4)
    y = layers.chunk_scan_torch(
        x, dt, A, B, C, 32, initial_states=h0, dt_limit=(0.05, 0.2)
    )
    ref = sequential_scan(x, dt.clamp(0.05, 0.2), A, B, C, h0)
    torch.testing.assert_close(y, ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("shape", [(2, 128, 4, 8, 2, 4, 32), SHAPES[3]])
def test_scan_matches_ssd_minimal(shape):
    """mamba_ssm's ssd_minimal is the Mamba-2 paper's reference listing of the scan."""
    try:
        from mamba_ssm.modules.ssd_minimal import ssd_minimal_discrete
    except (ImportError, RuntimeError):
        pytest.skip("needs mamba_ssm")
    *dims, chunk_size = shape
    x, dt, A, B, C, h0 = random_scan_inputs(*dims)
    heads_per_group = x.shape[2] // B.shape[2]
    ref, _ = ssd_minimal_discrete(
        x * dt[..., None],
        A * dt,
        B.repeat_interleave(heads_per_group, dim=2),
        C.repeat_interleave(heads_per_group, dim=2),
        chunk_size,
        initial_states=h0[:, None],
    )

    y64 = layers.chunk_scan_torch(x, dt, A, B, C, chunk_size, initial_states=h0)
    torch.testing.assert_close(y64, ref, rtol=1e-12, atol=1e-12)

    y32 = layers.chunk_scan_torch(
        *(t.float() for t in (x, dt, A, B, C)), chunk_size, initial_states=h0.float()
    )
    assert max_rel_err(y32, ref) < 1e-5


def test_gated_norm_matches_formula():
    g = torch.Generator().manual_seed(0)
    x, z = torch.randn(2, 2, 5, 64, generator=g, dtype=torch.float64)
    norm = layers.GatedRMSNorm(64)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5, generator=g)
    w = norm.weight.double()
    ref = x / torch.sqrt(x.square().mean(-1, keepdim=True) + 1e-5) * w
    ref = ref * z * torch.sigmoid(z)

    torch.testing.assert_close(norm.double()(x, z), ref, rtol=1e-12, atol=1e-12)
    y32 = norm.float()(x.float(), z.float())
    assert y32.dtype == torch.float32
    torch.testing.assert_close(y32, ref.float(), rtol=1e-5, atol=1e-6)


def hydra_layer(**kwargs):
    torch.manual_seed(0)
    layer = layers.Hydra(d_model=32, d_state=4, headdim=8, chunk_size=16, **kwargs)
    with torch.no_grad():
        layer.A_log.uniform_(-1, 1)
    return layer.eval()


@pytest.mark.parametrize("learnable_init_states", [False, True])
def test_hydra_cpu_forward(learnable_init_states):
    layer = hydra_layer(learnable_init_states=learnable_init_states)
    if learnable_init_states:
        with torch.no_grad():
            layer.init_states.normal_()
    u = torch.randn(2, 50, 32)
    with torch.no_grad(), pytest.warns(UserWarning, match="not on CUDA"):
        y = layer(u)
    with torch.no_grad():
        ref = copy.deepcopy(layer).double()(u.double())
    assert y.shape == u.shape and y.dtype == u.dtype
    assert ref.abs().max() > 0
    assert max_rel_err(y, ref) < 1e-5


def test_scan_gradients():
    x, dt, A, B, C, h0 = random_scan_inputs(1, 20, 2, 3, 1, 4)
    inputs = [t.requires_grad_() for t in (x, dt, A, B, C, h0)]

    def scan(x, dt, A, B, C, h0):
        return layers.chunk_scan_torch(x, dt, A, B, C, 8, initial_states=h0)

    assert torch.autograd.gradcheck(scan, inputs)


def test_gated_norm_gradients():
    x, z = torch.randn(2, 2, 3, 16, dtype=torch.float64).requires_grad_()
    norm = layers.GatedRMSNorm(16).double()
    assert torch.autograd.gradcheck(norm, (x, z))


def test_hydra_cpu_backward():
    layer = hydra_layer(learnable_init_states=True).train()
    with pytest.warns(UserWarning, match="not on CUDA"):
        layer(torch.randn(2, 50, 32)).square().mean().backward()
    for name, p in layer.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name


def test_hydra3_cpu_raises():
    layers._import_mamba()
    if layers.mamba3_siso_combined is None:
        pytest.skip("needs the Mamba-3 mamba_ssm build")
    layer = layers.Hydra3(d_model=32, d_state=8, headdim=8).eval()
    with torch.no_grad(), pytest.raises(NotImplementedError, match="only on CUDA"):
        layer(torch.randn(1, 20, 32))


DATA_DIR = pathlib.Path(__file__).parent / "data"


def test_predbed_hydra_cpu(tmp_path, monkeypatch):
    """hound_predbed runs a Hydra model on CPU."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    params = json.loads((DATA_DIR / "params_sc3.json").read_text())
    params["model"]["trunk"].append(
        dict(name="HydraTower", channels=32, repeat=1, d_state=4, headdim=8)
    )
    torch.manual_seed(0)
    model = seqnn.SeqNN(params["model"])

    params_file = tmp_path / "params.json"
    params_file.write_text(json.dumps(params))
    model_file = tmp_path / "model.pth"
    torch.save(model.model.state_dict(), model_file)
    bed_file = tmp_path / "sites.bed"
    bed_file.write_text("chrI\t100000\t100500\nchrII\t400000\t400500\n")
    out_dir = tmp_path / "out"
    argv = ["hound_predbed", "-f", f"{DATA_DIR}/sc3.fa.gz", "-o", str(out_dir)]
    monkeypatch.setattr(
        sys, "argv", argv + [str(params_file), str(model_file), str(bed_file)]
    )
    with pytest.warns(UserWarning, match="not on CUDA"):
        hound_predbed.main()
    with h5py.File(out_dir / "predict.h5") as h5:
        preds = h5["preds"][:]
    assert preds.shape == (2, 2, model.output_length())
    assert np.isfinite(preds).all()


def cuda_kernels_available():
    layers._import_mamba()
    return torch.cuda.is_available() and layers.mamba_chunk_scan_combined is not None


@pytest.mark.skipif(not cuda_kernels_available(), reason="needs a GPU and mamba_ssm")
def test_hydra_cpu_matches_cuda():
    """The CPU path against the Triton kernels in IEEE float32.

    Runs in a fresh process: Triton fixes a kernel's float32 precision when it first
    compiles it in a process, so TRITON_F32_DEFAULT must be set before then.
    """
    env = dict(os.environ, TRITON_F32_DEFAULT="ieee")
    subprocess.run([sys.executable, __file__], env=env, check=True)


def compare_cpu_cuda():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # the norm alone first: nothing in this fresh process has imported mamba_ssm yet
    norm = layers.GatedRMSNorm(512)
    x, z = torch.randn(2, 2, 700, 512)
    err = max_rel_err(norm(x, z), norm.cuda()(x.cuda(), z.cuda()).cpu().double())
    print(f"GatedRMSNorm: max |CPU - CUDA| / max |CUDA| = {err:.2e}")
    assert err < 1e-5
    # (d_state, headdim); Cerberus uses (1, 128); (4, 256) covers a larger state and head dim
    for d_state, headdim in [(1, 128), (4, 256), (4, 128)]:
        torch.manual_seed(0)
        layer = layers.Hydra(d_model=256, d_state=d_state, headdim=headdim).eval()
        with torch.no_grad():
            layer.A_log.uniform_(-1, 1)
            u = torch.randn(2, 700, 256)
            y_cpu = layer(u)
            y_cuda = layer.cuda()(u.cuda()).cpu()
        err = max_rel_err(y_cpu, y_cuda.double())
        print(
            f"d_state={d_state} headdim={headdim}: max |CPU - CUDA| / max |CUDA| = {err:.2e}"
        )
        assert err < 1e-5


if __name__ == "__main__":
    assert os.environ.get("TRITON_F32_DEFAULT") == "ieee"
    compare_cpu_cuda()
