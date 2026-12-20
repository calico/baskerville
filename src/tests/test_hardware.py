import torch

from baskerville.hardware import check_mixed_precision


def test_no_mixed_precision_without_cuda(monkeypatch):
    """Scripts autocast when this is truthy, so without CUDA it must be False."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert check_mixed_precision() is False
