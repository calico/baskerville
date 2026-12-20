import pathlib
import sys

import torch

from baskerville.scripts import hound_predbed

DATA_DIR = pathlib.Path(__file__).parent / "data"


def test_predbed_predicts_in_eval_mode(tmp_path, monkeypatch):
    """Every module runs in eval mode: BatchNorm on its running statistics, no dropout."""
    bed_file = tmp_path / "sites.bed"
    bed_file.write_text("chrI\t100000\t100500\nchrII\t400000\t400500\n")
    argv = ["hound_predbed", "-f", f"{DATA_DIR}/sc3.fa.gz", "-o", str(tmp_path)]
    argv += [f"{DATA_DIR}/params_sc3.json", f"{DATA_DIR}/sc3_model.pth", str(bed_file)]
    monkeypatch.setattr(sys, "argv", argv)

    training = set()
    hook = torch.nn.modules.module.register_module_forward_pre_hook(
        lambda module, args: training.add(module.training)
    )
    try:
        hound_predbed.main()
    finally:
        hook.remove()
    assert training == {False}
