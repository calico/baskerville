#!/usr/bin/env python
"""Offline tests for the GCP backend + folds.json alignment in hound_eval_folds.

No real GCS or Batch calls — staging/runner/fetch are monkeypatched and the
built job commands are captured for assertions.
"""

import json
import os
from pathlib import Path

import pytest

from baskerville import dataset
from baskerville.scripts import hound_eval_folds as hef


class MockArgs:
    """Mock arguments object for eval_folds (mirrors the argparse defaults)."""

    def __init__(self, **kwargs):
        # eval options
        self.genes_gtf = None
        self.targets_file = None
        self.span = False
        self.pseudo_qtl = None
        self.seq_step = 1
        self.aggregate_genes = False
        self.out_dir = "models"
        self.rank_corr = False
        self.rc = False
        self.save = False
        self.shifts = "0"
        self.step = 1
        self.test_only = False
        self.valid_only = False
        self.targets_gene_file = None
        self.avg_pool = None
        self.untransform = False
        self.log1p_squashed = False
        # replication options
        self.crosses = 1
        self.conda_env = "torch2.6"
        self.fold_subset = None
        self.name = "fold"
        self.processes = 1
        self.queue = "l4"
        self.restart = False
        self.params_file = "params.json"
        self.data_dirs = ["/data/hg38"]
        # runner backend (add_argparse_group)
        self.backend = "gcp"
        self.gcp_project = None
        self.gcp_region = None
        self.gcp_zone = None
        self.gcp_image = None
        self.gcp_output_dir = None
        self.gcp_data_dir = "gs://bucket/data"
        self.gcp_data_local = "/workspace/data"
        self.gcp_stage_dir = None
        self.gcp_stage_local = "/workspace/stage"
        self.gcp_provisioning = "standard"
        self.gcp_service_account = None
        self.gcp_fetch_output = ""  # skip local fetch in tests

        for key, value in kwargs.items():
            setattr(self, key, value)


class FakeJob:
    """Captures the cmd + kwargs each Job() call was built with."""

    def __init__(self, cmd, **kwargs):
        self.cmd = cmd
        self.kwargs = kwargs


def _make_models_dir(base, num_folds, test_fold, valid_fold, crosses=1):
    """Create f{fi}c{ci}/train/{model_best.pth,folds.json} under base/models."""
    out_dir = os.path.join(base, "models")
    for ci in range(crosses):
        for fi in range(num_folds):
            train_dir = os.path.join(out_dir, f"f{fi}c{ci}", "train")
            os.makedirs(train_dir, exist_ok=True)
            open(os.path.join(train_dir, "model_best.pth"), "wb").close()
            with open(os.path.join(train_dir, "folds.json"), "w") as f:
                json.dump(
                    {
                        "fold": fi,
                        "cross": ci,
                        "num_folds": num_folds,
                        "test_fold": test_fold,
                        "valid_fold": valid_fold,
                        "train_folds": [
                            i
                            for i in range(num_folds)
                            if i not in (test_fold, valid_fold)
                        ],
                    },
                    f,
                )
    return out_dir


def _make_mirrored_models_dir(
    base, num_folds, test_fold, valid_fold, gcs_dir, crosses=1
):
    """Mimic a GCP-trained tree mirrored back locally: folds.json + a gcp_run.json
    marker, but NO model_best.pth (the train mirror excludes .pth)."""
    out_dir = os.path.join(base, "models")
    for ci in range(crosses):
        for fi in range(num_folds):
            train_dir = os.path.join(out_dir, f"f{fi}c{ci}", "train")
            os.makedirs(train_dir, exist_ok=True)
            with open(os.path.join(train_dir, "folds.json"), "w") as f:
                json.dump(
                    {
                        "fold": fi,
                        "cross": ci,
                        "num_folds": num_folds,
                        "test_fold": test_fold,
                        "valid_fold": valid_fold,
                    },
                    f,
                )
    hef.stage_cache.write_run_marker(
        out_dir,
        backend="gcp",
        output_dir_gcs=gcs_dir,
        gcp_data_dir="gs://bucket/data",
        gcp_image="img:tag",
        gcp_project="proj",
        gcp_region="us-west1",
        gcp_zone=None,
    )
    return out_dir


def _patch_gcp(monkeypatch, num_folds):
    """Stub out all GCS/staging/runner calls; return the captured-jobs list."""
    captured = []

    monkeypatch.setattr(
        hef.stage_cache,
        "stage_file",
        lambda p, t, **k: ("sha", f"/workspace/cache/{t}/x"),
    )
    monkeypatch.setattr(
        hef.stage_cache,
        "stage_dir",
        lambda p, t, **k: ("modelsha", "/workspace/cache/models/abcd"),
    )
    monkeypatch.setattr(
        hef,
        "read_json_gcs",
        lambda uri: {f"fold{i}": {} for i in range(num_folds)},
    )
    # True for model weights (so marker mode finds them in GCS), False for the
    # acc.txt done-check (so jobs aren't skipped as already complete).
    # fold_utils.model_present uses its own module's gcs_file_exist, so patch both.
    _model_check = lambda uri: uri.rstrip("/").endswith("model_best.pth")
    monkeypatch.setattr(hef, "gcs_file_exist", _model_check)
    monkeypatch.setattr(hef.fold_utils, "gcs_file_exist", _model_check)
    monkeypatch.setattr(hef, "download_folder_from_gcs", lambda *a, **k: None)

    class FakeRunner:
        Job = FakeJob

        @staticmethod
        def multi_run(jobs, **kwargs):
            captured.extend(jobs)

    monkeypatch.setattr(hef, "make_runner", lambda *a, **k: FakeRunner)
    monkeypatch.setattr(hef, "announce_gcp_image", lambda *a, **k: None)
    return captured


def test_gcp_command_uses_container_paths_and_mounts(tmp_path, monkeypatch):
    out_dir = _make_models_dir(tmp_path, num_folds=2, test_fold=0, valid_fold=1)
    captured = _patch_gcp(monkeypatch, num_folds=2)

    args = MockArgs(out_dir=out_dir, test_only=True)  # one eval job per replicate
    hef.eval_folds(args)

    # 2 folds × test_only → one job each (ei == test_fold)
    assert len(captured) == 2
    job = captured[0]

    # bare container command — no conda activation, writes under /workspace/out
    assert "conda activate" not in job.cmd
    assert "echo $HOSTNAME" not in job.cmd
    assert job.cmd.startswith("hound_eval ")
    assert " -o /workspace/out/" in job.cmd
    # container-staged params + model + mounted data, not local paths
    assert "/workspace/cache/models/abcd/f0c0/train/model_best.pth" in job.cmd
    assert "/workspace/cache/params/x" in job.cmd
    assert "/workspace/data/hg38" in job.cmd

    # output upload + both fuse mounts (dataset + content cache) are wired up
    assert job.kwargs["output_dir_gcs"].startswith("gs://")
    mounts = job.kwargs["data_mounts"]
    assert len(mounts) == 2
    local_targets = {m.local_path for m in mounts}
    assert "/workspace/data" in local_targets
    assert hef.stage_cache.CONTAINER_CACHE_MOUNT in local_targets

    # run-identity labels: kind=eval, run == basename of the output dir, fold set
    labels = job.kwargs["labels"]
    assert labels["gcprunner_kind"] == "eval"
    assert labels["gcprunner_run"] == os.path.basename(job.kwargs["output_dir_gcs"])
    assert labels["gcprunner_fold"].startswith("f")


def test_valid_only_honors_folds_json(tmp_path, monkeypatch):
    # 4 folds, training held out fold0 as test and fold3 as valid (e.g. cross>0).
    # The old convention (valid == fi+1 == 1) would pick the wrong fold.
    out_dir = _make_models_dir(tmp_path, num_folds=4, test_fold=0, valid_fold=3)
    captured = _patch_gcp(monkeypatch, num_folds=4)

    args = MockArgs(out_dir=out_dir, fold_subset=1, valid_only=True)
    hef.eval_folds(args)

    assert len(captured) == 1
    assert " --split fold3" in captured[0].cmd
    assert " --split fold1" not in captured[0].cmd


def test_default_evaluates_all_folds(tmp_path, monkeypatch):
    out_dir = _make_models_dir(tmp_path, num_folds=3, test_fold=0, valid_fold=2)
    captured = _patch_gcp(monkeypatch, num_folds=3)

    args = MockArgs(out_dir=out_dir, fold_subset=1)  # one replicate, all eval folds
    hef.eval_folds(args)

    splits = sorted(c.cmd.split(" --split fold")[1].split()[0] for c in captured)
    assert splits == ["0", "1", "2"]


def test_eval_gcp_uses_queue(tmp_path, monkeypatch):
    out_dir = _make_models_dir(tmp_path, num_folds=2, test_fold=0, valid_fold=1)
    captured = _patch_gcp(monkeypatch, num_folds=2)

    hef.eval_folds(MockArgs(out_dir=out_dir, fold_subset=1, test_only=True, queue="l4"))

    eval_jobs = [j for j in captured if j.cmd.startswith("hound_eval ")]
    assert eval_jobs
    for j in eval_jobs:
        assert j.kwargs["queue"] == "l4"


def test_read_fold_splits_from_json(tmp_path):
    train_dir = tmp_path / "f0c1" / "train"
    train_dir.mkdir(parents=True)
    (train_dir / "folds.json").write_text(
        json.dumps({"test_fold": 0, "valid_fold": 2, "num_folds": 4})
    )
    assert hef._read_fold_splits(str(train_dir), 4, 0, 1) == (0, 2)


def test_read_fold_splits_fallback_warns(tmp_path, capsys):
    train_dir = tmp_path / "f1c0" / "train"
    train_dir.mkdir(parents=True)  # no folds.json

    test_fold, valid_fold = hef._read_fold_splits(str(train_dir), 4, 1, 0)

    expected = dataset.compute_fold_splits(4, 1, 0)
    assert (test_fold, valid_fold) == (expected["test"], expected["valid"])
    assert "not found" in capsys.readouterr().out


def test_gcp_requires_data_dir(tmp_path, monkeypatch):
    out_dir = _make_models_dir(tmp_path, num_folds=2, test_fold=0, valid_fold=1)
    _patch_gcp(monkeypatch, num_folds=2)
    args = MockArgs(out_dir=out_dir, gcp_data_dir=None)
    with pytest.raises(ValueError, match="gcp_data_dir"):
        hef.eval_folds(args)


# --------------------------------------------------------------------------
# marker mode: GCP-trained models read straight from GCS (no staging)
# --------------------------------------------------------------------------


def test_marker_mode_reads_gcs_without_staging(tmp_path, monkeypatch):
    gcs_dir = "gs://my-bucket/output/train/deadbeef"
    out_dir = _make_mirrored_models_dir(
        tmp_path, num_folds=2, test_fold=0, valid_fold=1, gcs_dir=gcs_dir
    )
    captured = _patch_gcp(monkeypatch, num_folds=2)
    # staging the models tree must NOT happen in marker mode
    monkeypatch.setattr(
        hef.stage_cache,
        "stage_dir",
        lambda *a, **k: pytest.fail("stage_dir called in marker mode"),
    )

    # marker supplies the GCP config — omit it from the CLI (region unset)
    args = MockArgs(
        out_dir=out_dir,
        test_only=True,
        gcp_data_dir=None,
        gcp_image=None,
        gcp_project=None,
        gcp_region=None,
    )
    hef.eval_folds(args)

    assert len(captured) == 2
    job = captured[0]
    # weights come from the mounted GCS dir, not the content cache
    assert "/workspace/models/f0c0/train/model_best.pth" in job.cmd
    assert "/workspace/cache/models" not in job.cmd

    # three fuse mounts: dataset + cache + GCS models
    mounts = job.kwargs["data_mounts"]
    assert len(mounts) == 3
    assert gcs_dir in {m.gcs_uri for m in mounts}
    assert hef.fold_utils.GCP_MODELS_MOUNT in {m.local_path for m in mounts}


def test_marker_mode_inherits_gcp_config(tmp_path, monkeypatch):
    gcs_dir = "gs://my-bucket/output/train/abc123"
    out_dir = _make_mirrored_models_dir(
        tmp_path, num_folds=2, test_fold=0, valid_fold=1, gcs_dir=gcs_dir
    )
    _patch_gcp(monkeypatch, num_folds=2)

    args = MockArgs(
        out_dir=out_dir,
        test_only=True,
        gcp_data_dir=None,
        gcp_image=None,
        gcp_project=None,
        gcp_region=None,  # unset → inherited from marker
    )
    hef.eval_folds(args)

    assert args.gcp_data_dir == "gs://bucket/data"
    assert args.gcp_image == "img:tag"
    assert args.gcp_project == "proj"
    assert args.gcp_region == "us-west1"


def test_marker_mode_explicit_flag_wins(tmp_path, monkeypatch):
    gcs_dir = "gs://my-bucket/output/train/abc123"
    out_dir = _make_mirrored_models_dir(
        tmp_path, num_folds=2, test_fold=0, valid_fold=1, gcs_dir=gcs_dir
    )
    _patch_gcp(monkeypatch, num_folds=2)

    # explicitly-passed flags must not be overwritten by the marker. region now
    # defaults to None, so an explicit value is distinguishable and wins too.
    args = MockArgs(
        out_dir=out_dir,
        test_only=True,
        gcp_data_dir="gs://other/data",
        gcp_image=None,
        gcp_project=None,
        gcp_region="europe-west4",
    )
    hef.eval_folds(args)

    assert args.gcp_data_dir == "gs://other/data"
    assert args.gcp_region == "europe-west4"


def test_run_marker_roundtrip(tmp_path):
    out_dir = str(tmp_path / "models")
    path = hef.stage_cache.write_run_marker(
        out_dir, backend="gcp", output_dir_gcs="gs://b/run", gcp_zone=None
    )
    assert path.endswith(hef.stage_cache.RUN_MARKER_NAME)
    marker = hef.stage_cache.read_run_marker(out_dir)
    assert marker["backend"] == "gcp"
    assert marker["output_dir_gcs"] == "gs://b/run"
    assert marker["gcp_zone"] is None
    # absent marker → None
    assert hef.stage_cache.read_run_marker(str(tmp_path / "nope")) is None


def _gcp_output_dir(tmp_path, monkeypatch, **kwargs):
    out_dir = _make_models_dir(tmp_path, num_folds=2, test_fold=0, valid_fold=1)
    captured = _patch_gcp(monkeypatch, num_folds=2)
    hef.eval_folds(MockArgs(out_dir=out_dir, test_only=True, **kwargs))
    return captured[0].kwargs["output_dir_gcs"]


def test_gcp_output_dir_keyed_on_options(tmp_path, monkeypatch):
    """Output-changing options start fresh; identical reruns resume."""
    base = _gcp_output_dir(tmp_path, monkeypatch)
    assert _gcp_output_dir(tmp_path, monkeypatch) == base
    assert _gcp_output_dir(tmp_path, monkeypatch, rc=True) != base
    assert _gcp_output_dir(tmp_path, monkeypatch, shifts="0,1") != base


def test_combined_run_resumes_only_after_both_reports(tmp_path, monkeypatch):
    out = _make_models_dir(tmp_path, num_folds=2, test_fold=0, valid_fold=1)
    jobs = _patch_gcp(monkeypatch, num_folds=2)
    monkeypatch.setattr(
        hef, "gcs_file_exist", lambda p: p.endswith("acc.txt") or "fold1/" in p
    )
    hef.eval_folds(
        MockArgs(
            out_dir=out,
            fold_subset=1,
            genes_gtf="genes.gtf",
            span=True,
            seq_step=2,
            pseudo_qtl=0.125,
        )
    )
    assert len(jobs) == 1
    cmd = jobs[0].cmd
    for flag in (
        "--split fold0",
        "--genes_gtf /workspace/cache/gtf/x",
        "--seq_step 2",
        "--pseudo_qtl 0.125",
        "--span",
    ):
        assert flag in cmd
    assert jobs[0].kwargs["queue"] == "l4"


def test_combined_run_stages_per_dataset_annotations_and_keys(tmp_path, monkeypatch):
    out = _make_models_dir(tmp_path, num_folds=2, test_fold=0, valid_fold=1)
    jobs = _patch_gcp(monkeypatch, num_folds=2)
    monkeypatch.setattr(
        hef.stage_cache,
        "stage_file",
        lambda path, kind: (path, f"/workspace/cache/{kind}/{path}"),
    )

    def run(gtfs, **kwargs):
        jobs.clear()
        hef.eval_folds(
            MockArgs(
                out_dir=out,
                data_dirs=["/data/hg38", "/data/mm10"],
                fold_subset=1,
                test_only=True,
                genes_gtf=gtfs,
                **kwargs,
            )
        )
        return jobs[0].kwargs["output_dir_gcs"]

    key = run("human.gtf,mouse.gtf")
    assert len(jobs) == 2
    assert "--genes_gtf /workspace/cache/gtf/human.gtf" in jobs[0].cmd
    assert "--genes_gtf /workspace/cache/gtf/mouse.gtf" in jobs[1].cmd
    assert run("human.gtf,mouse.gtf") == key
    assert run("human.gtf,updated.gtf") != key
    assert run("human.gtf,mouse.gtf", pseudo_qtl=0.1) != key


def test_local_rerun_on_changed_command_or_restart(tmp_path, monkeypatch):
    out = _make_models_dir(tmp_path, num_folds=2, test_fold=0, valid_fold=1)
    data = tmp_path / "data"
    data.mkdir()
    (data / "statistics.json").write_text(json.dumps({"fold0": {}, "fold1": {}}))
    jobs = _patch_gcp(monkeypatch, num_folds=2)

    def run(**kwargs):
        jobs.clear()
        options = dict(out_dir=out, backend="slurm", data_dirs=[str(data)])
        hef.eval_folds(MockArgs(fold_subset=1, test_only=True, **options | kwargs))
        return [job.cmd for job in jobs]

    (cmd,) = run()
    fold = Path(out, "f0c0/eval/fold0")
    assert (fold / "cmd.txt").read_text() == cmd
    (fold / "acc.txt").write_text("done")
    assert run() == []
    assert run(restart=True) == [cmd]
    (rc_cmd,) = run(rc=True)
    assert (fold / "cmd.txt").read_text() == rc_cmd
    # The old reports are removed, so a failed rerun is scheduled again.
    assert not (fold / "acc.txt").exists()
    assert run(rc=True) == [rc_cmd]


def test_local_command_carries_transform_flags(tmp_path, monkeypatch):
    out = _make_models_dir(tmp_path, num_folds=2, test_fold=0, valid_fold=1)
    data = tmp_path / "data"
    data.mkdir()
    (data / "statistics.json").write_text(json.dumps({"fold0": {}, "fold1": {}}))
    jobs = _patch_gcp(monkeypatch, num_folds=2)
    hef.eval_folds(
        MockArgs(
            out_dir=out,
            backend="slurm",
            data_dirs=[str(data)],
            fold_subset=1,
            test_only=True,
            avg_pool=2,
            untransform=True,
            log1p_squashed=True,
        )
    )
    (cmd,) = [job.cmd for job in jobs]
    assert " --avg_pool 2 --untransform --log1p_squashed" in cmd

    # falsy 0 must still be forwarded so hound_eval rejects it
    jobs_zero = _patch_gcp(monkeypatch, num_folds=2)
    hef.eval_folds(
        MockArgs(
            out_dir=out,
            backend="slurm",
            data_dirs=[str(data)],
            fold_subset=1,
            test_only=True,
            avg_pool=0,
        )
    )
    (cmd_zero,) = [job.cmd for job in jobs_zero]
    assert " --avg_pool 0" in cmd_zero


def test_eval_folds_f_list_and_flat_release_layout(tmp_path, monkeypatch, capsys):
    """hound_eval_folds supports --f_list and flat {fold_cross}/model_best.pth release directories."""
    out = tmp_path / "models"
    for fi in (0, 3):
        (out / f"f{fi}c0").mkdir(parents=True)
        (out / f"f{fi}c0" / "model_best.pth").write_bytes(b"")
    data = tmp_path / "data"
    data.mkdir()
    (data / "statistics.json").write_text(
        json.dumps({f"fold{i}": {} for i in range(4)})
    )
    jobs = _patch_gcp(monkeypatch, num_folds=4)
    hef.eval_folds(
        MockArgs(
            out_dir=str(out),
            backend="slurm",
            data_dirs=[str(data)],
            fold_subset_list="0,3",
            test_only=True,
        )
    )
    assert "folds.json not found" not in capsys.readouterr().out
    cmds = [job.cmd for job in jobs]
    assert len(cmds) == 2
    assert any(f"{out}/f0c0/model_best.pth" in c and "--split fold0" in c for c in cmds)
    assert any(f"{out}/f3c0/model_best.pth" in c and "--split fold3" in c for c in cmds)

    for bad in ("0,99", " , ", "0,0"):
        with pytest.raises(ValueError, match="f_list"):
            hef.eval_folds(
                MockArgs(
                    out_dir=str(out),
                    backend="slurm",
                    data_dirs=[str(data)],
                    fold_subset_list=bad,
                    test_only=True,
                )
            )

    # Explicit --f_list rejects missing models instead of silently skipping them
    with pytest.raises(FileNotFoundError, match="f2c0"):
        hef.eval_folds(
            MockArgs(
                out_dir=str(out),
                backend="slurm",
                data_dirs=[str(data)],
                fold_subset_list="0,2",
                test_only=True,
            )
        )


def test_eval_folds_transforms_require_cmd_marker(tmp_path, monkeypatch):
    """Existing local acc.txt without cmd.txt is reused only when no transforms are requested."""
    out = tmp_path / "models"
    eval_dir = out / "f0c0" / "eval" / "fold0"
    eval_dir.mkdir(parents=True)
    (out / "f0c0" / "train").mkdir(parents=True)
    (out / "f0c0" / "train" / "model_best.pth").write_bytes(b"")
    (eval_dir / "acc.txt").write_text("ok\n")
    data = tmp_path / "data"
    data.mkdir()
    (data / "statistics.json").write_text(json.dumps({"fold0": {}}))

    jobs_plain = _patch_gcp(monkeypatch, num_folds=1)
    hef.eval_folds(
        MockArgs(
            out_dir=str(out),
            backend="slurm",
            data_dirs=[str(data)],
            test_only=True,
        )
    )
    assert jobs_plain == []

    jobs_tf = _patch_gcp(monkeypatch, num_folds=1)
    hef.eval_folds(
        MockArgs(
            out_dir=str(out),
            backend="slurm",
            data_dirs=[str(data)],
            test_only=True,
            avg_pool=2,
            untransform=True,
            log1p_squashed=True,
        )
    )
    assert len(jobs_tf) == 1
    assert " --avg_pool 2 --untransform --log1p_squashed" in jobs_tf[0].cmd


def test_read_fold_splits_flat_checkpoint_prefers_adjacent_folds_json(tmp_path):
    """Flat f0c0/model_best.pth reads f0c0/folds.json, ignoring a stale f0c0/train/folds.json."""
    from baskerville.helpers import fold_utils

    fold_dir = tmp_path / "models" / "f0c0"
    train_dir = fold_dir / "train"
    train_dir.mkdir(parents=True)
    (fold_dir / "model_best.pth").write_bytes(b"")
    (fold_dir / "folds.json").write_text(json.dumps({"test_fold": 0, "valid_fold": 1}))
    (train_dir / "folds.json").write_text(json.dumps({"test_fold": 2, "valid_fold": 3}))

    assert fold_utils.read_fold_splits(str(train_dir), 4, 0, 0) == (0, 1)
