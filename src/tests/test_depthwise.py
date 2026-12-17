"""DepthwiseConv1d compiled (shifted sum) matches eager (F.conv1d), forward and grads.

CPU uses aot_eager: same traced graph, no C++ toolchain needed.
"""

import pytest
import torch

from baskerville.layers import DepthwiseConv1d

devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def compiled(conv, device):
    torch._dynamo.reset()  # each test recompiles forward; stay under the recompile limit
    backend = "inductor" if device == "cuda" else "aot_eager"
    return torch.compile(conv, backend=backend, fullgraph=True)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("kernel_size", [4, 7])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("dtype, tol", [(torch.float32, 1e-5), (torch.float64, 1e-12)])
def test_compiled_matches_eager(device, kernel_size, bias, dtype, tol):
    torch.manual_seed(0)
    conv = DepthwiseConv1d(24, kernel_size, bias=bias).to(device, dtype)
    x = torch.randn(2, 24, 100, device=device, dtype=dtype, requires_grad=True)

    results = []
    for f in (conv, compiled(conv, device)):
        conv.zero_grad()
        x.grad = None
        y = f(x)
        y.backward(torch.cos(y))
        results.append((y, x.grad, conv.weight.grad))
    for a, b in zip(*results):
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)


@pytest.mark.parametrize("device", devices)
def test_compiled_autocast_rounds_like_eager(device):
    """Under bf16 autocast, 1.001 rounds to 1, so the taps cancel exactly as in eager."""
    conv = DepthwiseConv1d(1, 3, bias=False).to(device)
    with torch.no_grad():
        conv.weight.copy_(torch.tensor([[[1.001, -1.0, 0.0]]]))
    x = torch.ones(1, 1, 8, device=device)
    with torch.autocast(device, dtype=torch.bfloat16):
        y_eager = conv(x)
        y_comp = compiled(conv, device)(x)
    assert y_comp.dtype == y_eager.dtype == torch.bfloat16
    assert torch.equal(y_comp, y_eager)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("kernel_size", [4, 7])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("dtype, tol", [(torch.float32, 1e-5), (torch.float64, 1e-12)])
def test_compiled_nlc_matches_eager(device, kernel_size, bias, dtype, tol):
    torch.manual_seed(0)
    conv = DepthwiseConv1d(24, kernel_size, bias=bias).to(device, dtype)
    x = torch.randn(2, 100, 24, device=device, dtype=dtype, requires_grad=True)

    torch._dynamo.reset()
    backend = "inductor" if device == "cuda" else "aot_eager"
    comp_fn = torch.compile(conv.forward_nlc, backend=backend, fullgraph=True)

    results = []
    for f in (conv.forward_nlc, comp_fn):
        conv.zero_grad()
        x.grad = None
        y = f(x)
        y.backward(torch.cos(y))
        results.append((y, x.grad, conv.weight.grad))
    for a, b in zip(*results):
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)
