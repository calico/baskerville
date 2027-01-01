"""Shared helpers for cross-fold evaluation (``hound_eval_folds``, ``hound_train_folds --eval``).

They (a) read the authoritative fold assignment a replicate was trained with,
(b) decide whether a replicate's weights exist (locally or in GCS marker mode),
(c) resolve the ``model_best.pth`` path to pass to the eval command, and (d)
link ``test`` to the held-out fold's eval dir.
"""

from __future__ import annotations

import json
import os

from baskerville import dataset
from baskerville.helpers.gcs_utils import gcs_file_exist

# Container mount point for a GCP-trained models tree read straight from GCS
# (marker mode). Distinct from the dataset (/workspace/data) and content-cache
# (/workspace/cache) mounts.
GCP_MODELS_MOUNT = "/workspace/models"


def read_fold_splits(train_dir, num_folds, fi, ci):
    """Return the ``(test_fold, valid_fold)`` training actually used.

    Training records the authoritative assignment in ``{train_dir}/folds.json``
    (see hound_train). Reading it keeps eval perfectly aligned with how the
    model was trained — in particular ``valid_fold = (fold + 1 + cross) %
    num_folds``, which is *not* ``fold + 1`` once cross > 0. Falls back to
    recomputing via the same ``dataset.compute_fold_splits`` if the file is
    missing (e.g. models trained before folds.json existed or flat release dirs).
    """
    train_dir = os.path.normpath(train_dir)
    parent_dir = os.path.dirname(train_dir)
    model_path = _local_model_path(train_dir)
    is_flat_release = os.path.dirname(model_path) == parent_dir and os.path.isfile(
        model_path
    )
    candidates = (
        (f"{parent_dir}/folds.json",)
        if is_flat_release
        else (f"{train_dir}/folds.json", f"{parent_dir}/folds.json")
    )
    for folds_file in candidates:
        if os.path.isfile(folds_file):
            with open(folds_file) as f:
                folds_log = json.load(f)
            return folds_log["test_fold"], folds_log["valid_fold"]
    if not is_flat_release:
        print(
            f"Warning: {train_dir}/folds.json not found; falling back to computed fold splits "
            f"for f{fi}c{ci}."
        )
    splits = dataset.compute_fold_splits(num_folds, fi, ci)
    return splits["test"], splits["valid"]


def fold_model_relpath(models_dir, fold_cross, filename="model_best.pth"):
    """Relative checkpoint path under ``models_dir`` (nested train/ or flat release layout)."""
    nested = f"{fold_cross}/train/{filename}"
    flat = f"{fold_cross}/{filename}"
    if not os.path.isfile(f"{models_dir}/{nested}") and os.path.isfile(
        f"{models_dir}/{flat}"
    ):
        return flat
    return nested


def _local_model_path(train_dir):
    """Return {train_dir}/model_best.pth, or flat {parent}/model_best.pth if only that exists."""
    fold_dir = os.path.dirname(os.path.normpath(train_dir))
    models_dir = os.path.dirname(fold_dir)
    fold_cross = os.path.basename(fold_dir)
    return os.path.join(models_dir, fold_model_relpath(models_dir, fold_cross))


def model_present(gcp_backend, gcs_models_dir, train_dir, fold_cross):
    """Whether a replicate's weights exist (GCS in marker mode, else local)."""
    if gcp_backend and gcs_models_dir is not None:
        return gcs_file_exist(f"{gcs_models_dir}/{fold_cross}/train/model_best.pth")
    return os.path.isfile(_local_model_path(train_dir))


def resolve_model_file(
    gcp_backend, gcs_models_dir, container_models_dir, train_dir, fold_cross
):
    """The ``model_best.pth`` path to pass to the eval command for this replicate."""
    if not gcp_backend:
        return _local_model_path(train_dir)
    if gcs_models_dir is not None:
        return f"{GCP_MODELS_MOUNT}/{fold_cross}/train/model_best.pth"
    models_dir = os.path.dirname(os.path.dirname(train_dir))
    return f"{container_models_dir}/{fold_model_relpath(models_dir, fold_cross)}"


def link_test_metrics(eval_dir, test_fold):
    """Symlink test -> fold{test_fold} and test.out -> fold{test_fold}.out.

    Relative targets so the links resolve wherever eval_dir lives. Targets may
    be dangling until eval completes. A stale link (e.g. left by the pre-GCP
    script that linked test -> fold{fi}, wrong when test_fold != fi for
    cross > 0) is repointed; a real file/dir at the link path is left alone.
    """
    os.makedirs(eval_dir, exist_ok=True)
    for name, target in (
        ("test", f"fold{test_fold}"),
        ("test.out", f"fold{test_fold}.out"),
    ):
        link = f"{eval_dir}/{name}"
        if os.path.islink(link):
            if os.readlink(link) == target:
                continue  # already correct
            os.unlink(link)  # stale link → repoint below
        elif os.path.lexists(link):
            continue  # real file/dir squatting the name → don't clobber
        os.symlink(target, link)
