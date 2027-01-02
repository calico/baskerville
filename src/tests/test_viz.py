import ast
import json
import os
import re
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from baskerville import gene as bgene, viz


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_plot_logo_pair_shared_ylim_and_validation():
    rng = np.random.default_rng(0)
    a = rng.normal(0.0, 0.5, size=(12, 4))
    b = rng.normal(0.0, 2.0, size=(12, 4))
    fig, (ax_a, ax_b) = viz.plot_logo_pair(
        a, b, labels=("Ref", "Alt"), variant_offset=5, title="demo"
    )
    try:
        assert ax_a.get_ylim() == ax_b.get_ylim()
        assert ax_a.get_ylabel() == "Ref"
        assert ax_b.get_ylabel() == "Alt"
        assert any(line.get_xdata()[0] == 5 for line in ax_a.lines)
    finally:
        plt.close(fig)

    with pytest.raises(ValueError):
        viz.plot_logo_pair(np.zeros((10, 4)), np.zeros((12, 4)))
    with pytest.raises(ValueError):
        viz.plot_logo_pair(np.zeros((10, 3)), np.zeros((10, 3)))


def test_mastiff_download_script_atomic_and_cli(tmp_path):
    script = REPO_ROOT / "releases" / "mastiff" / "download.sh"
    subprocess.run(["sh", "-n", str(script)], check=True)

    bad = subprocess.run(
        ["sh", str(script), "0", str(tmp_path), "bogus"],
        capture_output=True,
        text=True,
    )
    assert bad.returncode == 2

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_curl = bin_dir / "curl"
    fake_curl.write_text(
        "#!/bin/sh\n"
        'out=""\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = "-o" ]; then out="$2"; shift 2; else shift; fi\n'
        "done\n"
        'printf "partial" > "$out"\n'
        'if [ "${FAKE_CURL_FAIL:-0}" = "1" ]; then exit 22; fi\n'
    )
    fake_curl.chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}")

    dest_fail = tmp_path / "fail"
    res_fail = subprocess.run(
        ["sh", str(script), "0", str(dest_fail), "junction"],
        env=dict(env, FAKE_CURL_FAIL="1"),
    )
    assert res_fail.returncode != 0
    ckpt = dest_fail / "models_junction" / "f0c0" / "model_best.pth"
    assert not ckpt.exists()
    assert not list(dest_fail.rglob("*.tmp.*"))

    dest_ok = tmp_path / "ok"
    subprocess.run(
        ["sh", str(script), "0,1", str(dest_ok), "base"],
        env=env,
        check=True,
    )
    for f in (0, 1):
        assert (dest_ok / "models" / f"f{f}c0" / "model_best.pth").exists()
    assert (dest_ok / "models" / "LICENSE").exists()
    assert not list(dest_ok.rglob("*.tmp.*"))


def test_mastiff_notebooks_valid_and_self_contained():
    rel = REPO_ROOT / "releases" / "mastiff"
    nb_dir = REPO_ROOT / "notebooks"
    assert not (nb_dir / "visualization_helpers.py").exists()

    for name in ("mastiff_development.ipynb", "mastiff_junction_sqtl.ipynb"):
        nb = json.loads((nb_dir / name).read_text())
        assert nb["nbformat"] == 4
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            assert cell["outputs"] == []
            src = "".join(cell["source"])
            assert "visualization_helpers" not in src
            if not src.lstrip().startswith("%%"):
                ast.parse(src, filename=f"{name}:{cell['id']}")

    # Verify development notebook species track regexes match real target tables.
    dev_nb = json.loads((nb_dir / "mastiff_development.ipynb").read_text())
    setup_src = next(
        "".join(c["source"]) for c in dev_nb["cells"] if c["id"] == "dev-setup"
    )
    species_blocks = re.findall(
        r'"name":\s*"([^"]+)".*?"early_pat":\s*r"([^"]+)".*?"late_pat":\s*r"([^"]+)"',
        setup_src,
        flags=re.S,
    )
    assert len(species_blocks) == 5
    for sp_name, early_pat, late_pat in species_blocks:
        df = pd.read_csv(rel / f"targets_{sp_name}.txt", sep="\t", index_col=0)
        erx = df["identifier"].str.startswith("ERX")
        assert (erx & df["description"].str.contains(early_pat)).any(), sp_name
        assert (erx & df["description"].str.contains(late_pat)).any(), sp_name

    # Verify junction notebook track descriptions match targets_human_junction.txt.
    junc_df = pd.read_csv(rel / "targets_human_junction.txt", sep="\t", index_col=0)
    for desc in (
        "RNA:adipose_tissue",
        "JUNCTION:donor:adipose_tissue",
        "JUNCTION:acceptor:adipose_tissue",
    ):
        assert (junc_df["description"] == desc).any(), desc


def test_exon_base_resolution_gradient_sum_and_variant_offset():
    # Regression check for junction notebook 1-based -> 0-based coordinate math.
    seq_len, bin_size, variant_pos_1based = 786432, 16, 94262129
    seq_start = variant_pos_1based - seq_len // 2
    var_pos0 = variant_pos_1based - 1
    var_offset = var_pos0 - seq_start
    assert var_offset == 393215
    assert var_offset // bin_size == 24575

    # Regression check for development notebook base-resolution exon gradient sum.
    win_start, win_len = 100, 64
    gene = bgene.Gene("chr1", "-", {}, name="TEST")
    gene.add_exon(116, 132)
    grad_sig = np.zeros(win_len, dtype=np.float32)
    grad_sig[16:32] = 1.0
    exon_bins = gene.output_slice(win_start, win_len, model_stride=16)
    exon_bp = gene.output_slice(win_start, win_len, model_stride=1)
    assert grad_sig[exon_bins].sum() == 0.0
    assert grad_sig[exon_bp].sum() == 16.0

    # Verify the notebook's _shift_gene helper mirrors minus-strand exons exactly.
    dev_nb = json.loads(
        (REPO_ROOT / "notebooks" / "mastiff_development.ipynb").read_text()
    )
    helpers_src = next(
        "".join(c["source"]) for c in dev_nb["cells"] if c["id"] == "dev-helpers"
    )
    ns = {"bgene": bgene, "np": np, "plt": plt}
    exec(helpers_src, ns)
    mirrored = ns["_shift_gene"](gene, win_start, win_start + win_len, mirror=True)
    assert mirrored.strand == "+"
    [(m0, m1)] = [(e.begin, e.end) for e in mirrored.get_exons()]
    assert (m0, m1) == (32, 48)
    assert grad_sig[::-1][m0:m1].sum() == 16.0
