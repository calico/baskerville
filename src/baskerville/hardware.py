import contextlib
import os
from pathlib import Path
import sys

import torch


def check_mixed_precision():
    """True if the current GPU supports native mixed precision; False without CUDA."""
    if not torch.cuda.is_available():
        return False

    device = torch.cuda.current_device()
    capabilities = torch.cuda.get_device_capability(device)

    # Volta (SM70), Turing (SM75), Ampere (SM80+) support native mixed precision
    return capabilities >= (7, 0)


def configure_float32_precision(strict_ieee: bool = True) -> None:
    """Configure CUDA, cuDNN, and Triton float32 precision.

    When strict_ieee is True, disables TF32 across cuDNN convolutions, cuBLAS
    matmuls, and Triton tl.dot kernels, and scopes TRITON_CACHE_DIR per
    precision mode because Triton omits TRITON_F32_DEFAULT from its cache key.
    Call before model or Triton kernel compilation.
    """
    precision = "ieee" if strict_ieee else "tf32"
    allow_tf32 = not strict_ieee

    # Set legacy flags first, then PyTorch >= 2.9 per-op fp32_precision flags,
    # keeping conv and rnn aligned so cudnn.allow_tf32 / cudnn.flags() stay valid.
    torch.backends.cudnn.allow_tf32 = allow_tf32
    for attr in ("conv", "rnn"):
        sub = getattr(torch.backends.cudnn, attr, None)
        if sub is not None and hasattr(sub, "fp32_precision"):
            sub.fp32_precision = precision

    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = precision
    torch.set_float32_matmul_precision("highest" if strict_ieee else "high")

    os.environ["TRITON_F32_DEFAULT"] = precision
    triton_home = Path(os.environ.get("TRITON_HOME") or Path.home())
    cache_dir = Path(
        os.environ.get("TRITON_CACHE_DIR") or (triton_home / ".triton" / "cache")
    )
    if cache_dir.name in ("ieee", "tf32"):
        cache_dir = cache_dir.parent
    os.environ["TRITON_CACHE_DIR"] = str(cache_dir / precision)


@contextlib.contextmanager
def float32_precision(strict_ieee: bool = True):
    """Temporarily apply ``configure_float32_precision`` and restore on exit."""
    cudnn_allow = torch.backends.cudnn.allow_tf32
    cudnn_fp32 = {
        attr: getattr(torch.backends.cudnn, attr).fp32_precision
        for attr in ("conv", "rnn")
        if hasattr(getattr(torch.backends.cudnn, attr, None), "fp32_precision")
    }
    matmul_allow = torch.backends.cuda.matmul.allow_tf32
    matmul_fp32 = getattr(torch.backends.cuda.matmul, "fp32_precision", None)
    matmul_prec = torch.get_float32_matmul_precision()
    env_keys = ("TRITON_F32_DEFAULT", "TRITON_CACHE_DIR")
    prev_env = {k: os.environ.get(k) for k in env_keys}
    try:
        configure_float32_precision(strict_ieee=strict_ieee)
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = cudnn_allow
        for attr, val in cudnn_fp32.items():
            getattr(torch.backends.cudnn, attr).fp32_precision = val
        torch.backends.cuda.matmul.allow_tf32 = matmul_allow
        if matmul_fp32 is not None:
            torch.backends.cuda.matmul.fp32_precision = matmul_fp32
        torch.set_float32_matmul_precision(matmul_prec)
        for k, val in prev_env.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val


def warn_if_hydra3_float32(model: torch.nn.Module, mix_dtype: torch.dtype) -> bool:
    """Warn on stderr if a model with Hydra3 layers is scored with float32."""
    if mix_dtype != torch.float32 or not isinstance(model, torch.nn.Module):
        return False

    from baskerville.layers import Hydra3

    if any(isinstance(m, Hydra3) for m in model.modules()):
        print(
            "WARNING: Model contains Hydra3 (Mamba-3) layers; upstream "
            "mamba3_siso_combined casts Q, K, V, Trap, and Angles to bfloat16 "
            "even under --mix_dtype float32.",
            file=sys.stderr,
        )
        return True
    return False
