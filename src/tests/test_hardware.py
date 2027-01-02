import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from baskerville.hardware import (
    check_mixed_precision,
    configure_float32_precision,
    float32_precision,
    warn_if_hydra3_float32,
)
from baskerville.layers import Hydra3


@pytest.fixture
def restore_tf32_flags():
    """Snapshot and restore global PyTorch TF32 flags around precision tests."""
    cudnn_allow = torch.backends.cudnn.allow_tf32
    cudnn_fp32 = {
        attr: getattr(torch.backends.cudnn, attr).fp32_precision
        for attr in ("conv", "rnn")
        if hasattr(getattr(torch.backends.cudnn, attr, None), "fp32_precision")
    }
    matmul_allow = torch.backends.cuda.matmul.allow_tf32
    matmul_fp32 = getattr(torch.backends.cuda.matmul, "fp32_precision", None)
    matmul_prec = torch.get_float32_matmul_precision()
    yield
    torch.backends.cudnn.allow_tf32 = cudnn_allow
    for attr, val in cudnn_fp32.items():
        getattr(torch.backends.cudnn, attr).fp32_precision = val
    torch.backends.cuda.matmul.allow_tf32 = matmul_allow
    if matmul_fp32 is not None:
        torch.backends.cuda.matmul.fp32_precision = matmul_fp32
    torch.set_float32_matmul_precision(matmul_prec)


def test_no_mixed_precision_without_cuda(monkeypatch):
    """Scripts autocast when this is truthy, so without CUDA it must be False."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert check_mixed_precision() is False


def test_configure_float32_precision_strict_ieee_and_tf32(
    monkeypatch, tmp_path, restore_tf32_flags
):
    """Strict IEEE disables TF32 everywhere and isolates TRITON_CACHE_DIR; TF32 toggles back."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    monkeypatch.delenv("TRITON_F32_DEFAULT", raising=False)

    configure_float32_precision(strict_ieee=True)
    assert torch.backends.cudnn.allow_tf32 is False
    if hasattr(torch.backends.cudnn, "conv"):
        assert torch.backends.cudnn.conv.fp32_precision == "ieee"
    assert torch.backends.cuda.matmul.allow_tf32 is False
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        assert torch.backends.cuda.matmul.fp32_precision == "ieee"
    assert torch.get_float32_matmul_precision() == "highest"
    assert os.environ["TRITON_F32_DEFAULT"] == "ieee"
    assert Path(os.environ["TRITON_CACHE_DIR"]) == tmp_path / "triton" / "ieee"
    # Verify cudnn.flags() stays usable (no mixed legacy/new API RuntimeError).
    with torch.backends.cudnn.flags(benchmark=False):
        pass

    configure_float32_precision(strict_ieee=False)
    assert torch.backends.cudnn.allow_tf32 is True
    if hasattr(torch.backends.cudnn, "conv"):
        assert torch.backends.cudnn.conv.fp32_precision == "tf32"
    assert torch.backends.cuda.matmul.allow_tf32 is True
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        assert torch.backends.cuda.matmul.fp32_precision == "tf32"
    assert torch.get_float32_matmul_precision() == "high"
    assert os.environ["TRITON_F32_DEFAULT"] == "tf32"
    assert Path(os.environ["TRITON_CACHE_DIR"]) == tmp_path / "triton" / "tf32"


def test_configure_float32_precision_triton_cache_scoping(
    monkeypatch, tmp_path, restore_tf32_flags
):
    """TRITON_CACHE_DIR honors TRITON_HOME, defaults under ~/.triton/cache, and does not nest."""
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.delenv("TRITON_HOME", raising=False)
    monkeypatch.delenv("TRITON_F32_DEFAULT", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    configure_float32_precision(strict_ieee=True)
    expected_ieee = tmp_path / ".triton" / "cache" / "ieee"
    assert Path(os.environ["TRITON_CACHE_DIR"]) == expected_ieee

    # Repeated calls stay idempotent instead of nesting /ieee/ieee.
    configure_float32_precision(strict_ieee=True)
    assert Path(os.environ["TRITON_CACHE_DIR"]) == expected_ieee

    # Switching mode replaces the leaf precision dir cleanly.
    configure_float32_precision(strict_ieee=False)
    assert (
        Path(os.environ["TRITON_CACHE_DIR"]) == tmp_path / ".triton" / "cache" / "tf32"
    )

    # TRITON_HOME overrides Path.home() when TRITON_CACHE_DIR is unset.
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    triton_home = tmp_path / "custom_home"
    monkeypatch.setenv("TRITON_HOME", str(triton_home))
    configure_float32_precision(strict_ieee=True)
    assert (
        Path(os.environ["TRITON_CACHE_DIR"])
        == triton_home / ".triton" / "cache" / "ieee"
    )

    # Explicit TRITON_CACHE_DIR takes precedence over TRITON_HOME.
    explicit_cache = tmp_path / "explicit_cache"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(explicit_cache))
    configure_float32_precision(strict_ieee=True)
    assert Path(os.environ["TRITON_CACHE_DIR"]) == explicit_cache / "ieee"


def test_configure_float32_precision_legacy_pytorch_fallback(monkeypatch, tmp_path):
    """Falls back cleanly to allow_tf32 when fp32_precision attrs are absent."""
    fake_cudnn = SimpleNamespace(allow_tf32=True)
    fake_matmul = SimpleNamespace(allow_tf32=True)
    fake_cuda = SimpleNamespace(matmul=fake_matmul)
    recorded_matmul_prec = []

    monkeypatch.setattr(torch.backends, "cudnn", fake_cudnn)
    monkeypatch.setattr(torch.backends, "cuda", fake_cuda)
    monkeypatch.setattr(
        torch, "set_float32_matmul_precision", recorded_matmul_prec.append
    )
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("TRITON_F32_DEFAULT", raising=False)

    configure_float32_precision(strict_ieee=True)
    assert fake_cudnn.allow_tf32 is False
    assert fake_matmul.allow_tf32 is False
    assert recorded_matmul_prec == ["highest"]
    assert os.environ["TRITON_F32_DEFAULT"] == "ieee"
    assert Path(os.environ["TRITON_CACHE_DIR"]) == tmp_path / "ieee"


def test_float32_precision_context_manager_restores_state(
    monkeypatch, tmp_path, restore_tf32_flags
):
    """Context manager applies strict IEEE settings and restores flags/env on exit and error."""
    base_cache = tmp_path / "triton"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(base_cache))
    monkeypatch.delenv("TRITON_F32_DEFAULT", raising=False)
    configure_float32_precision(strict_ieee=False)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(base_cache))
    monkeypatch.delenv("TRITON_F32_DEFAULT", raising=False)

    with float32_precision(strict_ieee=True):
        assert torch.backends.cudnn.allow_tf32 is False
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.get_float32_matmul_precision() == "highest"
        assert os.environ["TRITON_F32_DEFAULT"] == "ieee"
        assert Path(os.environ["TRITON_CACHE_DIR"]) == base_cache / "ieee"

    assert torch.backends.cudnn.allow_tf32 is True
    assert torch.backends.cuda.matmul.allow_tf32 is True
    assert torch.get_float32_matmul_precision() == "high"
    assert "TRITON_F32_DEFAULT" not in os.environ
    assert Path(os.environ["TRITON_CACHE_DIR"]) == base_cache

    monkeypatch.setenv("TRITON_F32_DEFAULT", "tf32")
    with pytest.raises(RuntimeError, match="boom"):
        with float32_precision(strict_ieee=True):
            assert os.environ["TRITON_F32_DEFAULT"] == "ieee"
            raise RuntimeError("boom")

    assert torch.backends.cudnn.allow_tf32 is True
    assert torch.backends.cuda.matmul.allow_tf32 is True
    assert torch.get_float32_matmul_precision() == "high"
    assert os.environ["TRITON_F32_DEFAULT"] == "tf32"
    assert Path(os.environ["TRITON_CACHE_DIR"]) == base_cache


class _DummyHydra3(Hydra3):
    """Minimal Hydra3 subclass instantiable without CUDA / mamba_ssm."""

    def __init__(self):
        torch.nn.Module.__init__(self)


def test_warn_if_hydra3_float32(capsys):
    """Warns on stderr only when a Hydra3 model is scored under float32."""
    hydra3_model = torch.nn.Sequential(_DummyHydra3())
    plain_model = torch.nn.Sequential(torch.nn.Linear(4, 4))

    assert warn_if_hydra3_float32(hydra3_model, torch.float32) is True
    err = capsys.readouterr().err
    assert "Hydra3" in err
    assert "bfloat16" in err

    assert warn_if_hydra3_float32(hydra3_model, torch.bfloat16) is False
    assert capsys.readouterr().err == ""

    assert warn_if_hydra3_float32(plain_model, torch.float32) is False
    assert capsys.readouterr().err == ""

    assert warn_if_hydra3_float32(None, torch.float32) is False
    assert capsys.readouterr().err == ""
