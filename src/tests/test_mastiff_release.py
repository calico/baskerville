import ast
import json
import os
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from natsort import natsorted

from baskerville import dataset, dna, gene as bgene, seqnn, verification as V, viz


REPO_ROOT = Path(__file__).resolve().parents[2]
REL_DIR = REPO_ROOT / "releases" / "mastiff"
NB_DIR = REPO_ROOT / "notebooks"


def _load_nb(name: str) -> dict:
    return json.loads((NB_DIR / name).read_text())


def _cell_src(nb: dict, cell_id: str) -> str:
    return "".join(next(c for c in nb["cells"] if c["id"] == cell_id)["source"])


def test_mastiff_release_targets_and_params_consistency():
    """All 16 released Mastiff heads match their target tables and schemas."""
    expected_cols = [
        "identifier",
        "source",
        "assay",
        "clip",
        "scale",
        "sum_stat",
        "strand_pair",
        "description",
    ]
    specs = [
        ("params.json", None),
        ("params_junction.json", "targets_human_junction.txt"),
    ]
    for params_name, fixed_targets in specs:
        params = json.loads((REL_DIR / params_name).read_text())
        assert "pretrained_model" not in params["model"]
        for key in ("augment_rc", "augment_shift", "augment_crop"):
            assert key in params["train"]
            assert key not in params["model"]
        heads = natsorted(k for k in params["model"] if k.startswith("head_"))
        for head_key in heads:
            species = head_key.split("_", 2)[2]
            tpath = REL_DIR / (fixed_targets or f"targets_{species}.txt")
            df = pd.read_csv(tpath, sep="\t", index_col=0)
            assert list(df.columns) == expected_cols, tpath.name
            assert len(df) == params["model"][head_key]["num_targets"], tpath.name
            pair = dataset.strand_pair_indices(df)
            assert pair.shape == (len(df),)
            assert np.array_equal(pair[pair], np.arange(len(df))), tpath.name


def test_mastiff_download_script_atomic_and_cli(tmp_path):
    script = REL_DIR / "download.sh"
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


def test_mastiff_notebooks_structure_and_stage_filters():
    assert not (NB_DIR / "visualization_helpers.py").exists()

    for name in ("mastiff_development.ipynb", "mastiff_junction_sqtl.ipynb"):
        nb = _load_nb(name)
        assert nb["nbformat"] == 4
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            assert cell["outputs"] == []
            src = "".join(cell["source"])
            assert "visualization_helpers" not in src
            if src.lstrip().startswith("%%bash\n"):
                body = src.split("\n", 1)[1]
                subprocess.run(["bash", "-n"], input=body, text=True, check=True)
            else:
                ast.parse(src, filename=f"{name}:{cell['id']}")

    # Extract SPECIES list directly from dev-setup AST so we test the exact patterns.
    dev_nb = _load_nb("mastiff_development.ipynb")
    setup_tree = ast.parse(_cell_src(dev_nb, "dev-setup"))
    species_node = next(
        n.value
        for n in setup_tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "SPECIES" for t in n.targets)
    )
    ns = {"release_dir": str(REL_DIR)}
    species_list = eval(
        compile(ast.Expression(species_node), "<dev-setup>", "eval"), ns
    )
    assert len(species_list) == 5

    for sp in species_list:
        df = pd.read_csv(sp["targets"], sep="\t", index_col=0)
        erx = df["identifier"].str.startswith("ERX")
        early_mask = erx & df["description"].str.contains(sp["early_pat"])
        late_mask = erx & df["description"].str.contains(sp["late_pat"])
        assert early_mask.any(), sp["name"]
        assert late_mask.any(), sp["name"]
        assert not (early_mask & late_mask).any(), sp["name"]
        if sp["name"] == "opossum":
            early_descs = set(df.loc[early_mask, "description"])
            assert early_descs
            assert all(".4dpb." in d for d in early_descs), early_descs
            assert not any("14dpb" in d for d in early_descs), early_descs

    junc_df = pd.read_csv(REL_DIR / "targets_human_junction.txt", sep="\t", index_col=0)
    for desc in (
        "RNA:adipose_tissue",
        "JUNCTION:donor:adipose_tissue",
        "JUNCTION:acceptor:adipose_tissue",
    ):
        assert (junc_df["description"] == desc).any(), desc


def test_junction_notebook_executes_variant_offset_and_plot():
    nb = _load_nb("mastiff_junction_sqtl.ipynb")
    targets_df = pd.read_csv(
        REL_DIR / "targets_human_junction.txt", sep="\t", index_col=0
    )

    class _FakeFasta:
        def fetch(self, chrom, start, end):
            return "T" * (end - start)

    class _FakeTx:
        def __init__(self):
            g = bgene.Gene("chr8", "-", {}, name="ENSG00000164949")
            g.add_exon(94262000, 94262200)
            self.genes = {"ENSG00000164949.1": g}

    captured = {}

    class _FakeViz:
        @staticmethod
        def plot_snp(ref, alt, **kwargs):
            captured.update(kwargs)
            captured["ref_shape"] = ref.shape
            captured["alt_shape"] = alt.shape

    setup_tree = ast.parse(_cell_src(nb, "sqtl-setup"))
    fetch_fn = next(
        n
        for n in setup_tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "fetch_one_hot"
    )
    ns = {
        "np": np,
        "pd": pd,
        "dna": dna,
        "seq_len": 786432,
        "bin_size": 16,
        "fasta_open": _FakeFasta(),
        "transcriptome": _FakeTx(),
        "models": [],
        "targets_df": targets_df,
        "viz": _FakeViz,
        "predict_coverage": lambda models, seq, df, hi=0: np.zeros(
            (len(df), 786432 // 16), dtype=np.float32
        ),
    }
    exec(compile(ast.Module([fetch_fn], type_ignores=[]), "<sqtl-setup>", "exec"), ns)
    exec(_cell_src(nb, "sqtl-predict"), ns)
    assert ns["var_pos0"] == 94262128
    assert ns["var_offset"] == 393215
    assert ns["var_bin"] == 24575
    assert ns["seq_mut"][393215, 1] == 1.0  # C at 0-based offset
    assert ns["seq_mut"][393216, 3] == 1.0  # T untouched next door

    exec(_cell_src(nb, "sqtl-plot"), ns)
    assert captured["variant_pos_bp"] == 94262128
    assert captured["seq_start_bp"] == ns["seq_start"]
    assert captured["ref_shape"] == (3, 786432 // 16)


def test_development_notebook_executes_exon_sum_window_slice_and_output_slice(capsys):
    nb = _load_nb("mastiff_development.ipynb")
    win_start, win_len, bin_size = 100, 256, 16
    gene = bgene.Gene("chr1", "-", {}, name="SEMA3F")
    gene.add_exon(216, 232)  # relative [116, 132) inside [100, 356)

    captured_figs = []

    def _capture_show():
        captured_figs.append(plt.gcf())

    class _FakePlt:
        subplots = staticmethod(plt.subplots)
        show = staticmethod(_capture_show)

    helper_ns = {
        "bgene": bgene,
        "dataset": dataset,
        "dna": dna,
        "np": np,
        "plt": _FakePlt,
        "torch": torch,
        "viz": viz,
    }
    exec(_cell_src(nb, "dev-helpers"), helper_ns)

    # Test _shift_gene exact mirror alignment.
    mirrored = helper_ns["_shift_gene"](
        gene, win_start, win_start + win_len, mirror=True
    )
    assert mirrored.strand == "+"
    assert [(e.begin, e.end) for e in mirrored.get_exons()] == [(124, 140)]

    # Execute dev-predict with a unit exon gradient AND a 1000.0 distant spike.
    # Gene [216, 232) centers the 256-bp window at [96, 352) -> exon offset [120, 136).
    spike_cov = np.zeros(win_len // bin_size, dtype=np.float32)
    spike_cov[0] = 1000.0
    spike_cov[7] = 1.0  # visible bin near the exon
    grad_full = np.zeros((win_len, 4), dtype=np.float32)
    grad_full[0, 0] = 1000.0  # far outside visible gene window
    grad_full[120:136, 0] = 1.0  # 16 unit bases across the exon

    class _FakeTx:
        genes = {"SEMA3F": gene}

    class _FakeFasta:
        def fetch(self, chrom, start, end):
            return "A" * (end - start)

    df = pd.DataFrame(
        {
            "identifier": ["ERX1-", "ERX1+", "ERX2-", "ERX2+", "ERX3-", "ERX3+"],
            "source": ["s"] * 6,
            "assay": ["rna"] * 6,
            "clip": [768] * 6,
            "scale": [0.3] * 6,
            "sum_stat": ["sum_sqrt"] * 6,
            "strand_pair": [1, 0, 3, 2, 5, 4],
            "description": [
                "RNA:T.Cerebellum.early.M",
                "RNA:T.Cerebellum.early.M",
                "RNA:T.Cerebellum.late.M",
                "RNA:T.Cerebellum.late.M",
                "RNA:T.Other.M",
                "RNA:T.Other.M",
            ],
        }
    )
    predict_ns = dict(helper_ns)
    predict_ns.update(
        {
            "SPECIES": [
                {
                    "name": "synth",
                    "head": 0,
                    "targets_df": df,
                    "fasta_open": _FakeFasta(),
                    "tx": _FakeTx(),
                    "early_pat": r"RNA:.*\.Cerebellum\.early\.",
                    "late_pat": r"RNA:.*\.Cerebellum\.late\.",
                    "enhancer": (216, 232),
                }
            ],
            "seq_len": win_len,
            "bin_size": bin_size,
            "models": [],
            "configure_species_slice": lambda models, full_df, labels: full_df.loc[
                np.unique(
                    np.concatenate(
                        [labels, full_df.loc[labels, "strand_pair"].to_numpy()]
                    )
                )
            ],
            "predict_coverage": lambda models, seq, sub_df, hi: np.broadcast_to(
                spike_cov, (len(sub_df), len(spike_cov))
            ).copy(),
            "compute_gradients": lambda models, seq, gs, ti, sub_df, hi: (
                grad_full.copy()
            ),
        }
    )
    try:
        exec(_cell_src(nb, "dev-predict"), predict_ns)
        out = capsys.readouterr().out
        assert "exon grad sum=(16.000, 16.000)" in out, out
        assert len(captured_figs) == 1
        fig = captured_figs[0]
        # Every coverage and gradient axis must ignore the distant 1000.0 spike.
        for ax in fig.axes[:4]:
            assert ax.get_ylim()[1] < 20.0, ax.get_ylim()
    finally:
        for fig in captured_figs:
            plt.close(fig)

    # Verify dynamic output_slice + strand_pair matches full-head inference and gradients.
    params = {
        "seq_length": 64,
        "act_func": "silu",
        "trunk": [
            {"name": "ConvDNA", "out_channels": 8, "kernel_size": 3, "pool_size": 2},
            {
                "name": "ConvTower",
                "in_channels": 8,
                "out_channels": 8,
                "kernel_size": 3,
                "divisible_by": 4,
                "norm_type": "batch_sp_v2",
                "pool_size": 2,
                "repeat": 1,
                "num_species": 2,
            },
        ],
        "head_0_a": {
            "name": "Final",
            "in_channels": 8,
            "num_targets": 6,
            "act_func": "silu",
        },
        "head_1_b": {
            "name": "Final",
            "in_channels": 8,
            "num_targets": 6,
            "act_func": "silu",
        },
    }
    full_m = seqnn.SeqNN(params)
    full_m.set_device("cpu")
    V.fill_synthetic_weights(full_m.model)
    full_m.ensemble_rc = True
    full_m.strand_pair = dataset.strand_pair_indices(df)
    full_m.model.eval()

    sliced_m = seqnn.SeqNN(params)
    sliced_m.set_device("cpu")
    sliced_m.model.load_state_dict(full_m.model.state_dict(), strict=True)
    sliced_m.ensemble_rc = True
    sliced_m.model.eval()

    seq_1hot = V.synthetic_one_hot(64).T.astype(np.float32)
    full_y = helper_ns["predict_coverage"]([full_m], seq_1hot, df, hi=1)
    # Deliberately pass only one strand of a pair; configure_species_slice must close it.
    sub_df = helper_ns["configure_species_slice"]([sliced_m], df, np.array([2]))
    assert list(sub_df.index) == [2, 3]
    sliced_y = helper_ns["predict_coverage"]([sliced_m], seq_1hot, sub_df, hi=1)
    np.testing.assert_allclose(sliced_y, full_y[[2, 3]], rtol=1e-5, atol=1e-5)

    exon_bins = np.array([2, 3])
    full_g = helper_ns["compute_gradients"](
        [full_m], seq_1hot, exon_bins, np.array([2]), df, hi=1
    )
    sliced_g = helper_ns["compute_gradients"](
        [sliced_m], seq_1hot, exon_bins, np.array([0]), sub_df, hi=1
    )
    np.testing.assert_allclose(sliced_g, full_g, rtol=1e-5, atol=1e-5)
