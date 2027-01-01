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


def assert_strict_ieee_fp32(context: str) -> None:
    """Raise RuntimeError unless cuDNN, cuBLAS, and Triton are in strict IEEE FP32 mode."""
    problems: list[str] = []

    cudnn_conv = getattr(torch.backends.cudnn, "conv", None)
    if cudnn_conv is not None and hasattr(cudnn_conv, "fp32_precision"):
        if cudnn_conv.fp32_precision != "ieee":
            problems.append(
                f"cudnn.conv.fp32_precision={cudnn_conv.fp32_precision!r} (expected 'ieee')"
            )
    elif getattr(torch.backends.cudnn, "allow_tf32", None) is not False:
        problems.append(
            f"cudnn.allow_tf32={getattr(torch.backends.cudnn, 'allow_tf32', None)!r} (expected False)"
        )

    cudnn_rnn = getattr(torch.backends.cudnn, "rnn", None)
    if cudnn_rnn is not None and hasattr(cudnn_rnn, "fp32_precision"):
        if cudnn_rnn.fp32_precision != "ieee":
            problems.append(
                f"cudnn.rnn.fp32_precision={cudnn_rnn.fp32_precision!r} (expected 'ieee')"
            )

    matmul = torch.backends.cuda.matmul
    if hasattr(matmul, "fp32_precision"):
        if matmul.fp32_precision != "ieee":
            problems.append(
                f"cuda.matmul.fp32_precision={matmul.fp32_precision!r} (expected 'ieee')"
            )
    elif getattr(matmul, "allow_tf32", None) is not False:
        problems.append(
            f"cuda.matmul.allow_tf32={getattr(matmul, 'allow_tf32', None)!r} (expected False)"
        )

    triton_f32 = os.environ.get("TRITON_F32_DEFAULT", "")
    if triton_f32.lower() != "ieee":
        problems.append(f"TRITON_F32_DEFAULT={triton_f32!r} (expected 'ieee')")

    if problems:
        raise RuntimeError(
            f"Strict IEEE FP32 required in {context}, got non-IEEE state: {'; '.join(problems)}."
        )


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
