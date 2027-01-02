"""Shared helpers for cross-fold evaluation (``hound_eval_folds``, ``hound_train_folds --eval``).

They (a) read the authoritative fold assignment a replicate was trained with,
(b) decide whether a replicate's weights exist (locally or in GCS marker mode),
(c) resolve the ``model_best.pth`` path to pass to the eval command, and (d)
link ``test`` to the held-out fold's eval dir.
"""

from __future__ import annotations

import json
import os
import re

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


def parse_fold_list(fold_subset_list: str, num_folds: int | None = None) -> list[int]:
    """Parse and validate a comma-separated ``--f_list`` string."""
    tokens = [tok.strip() for tok in fold_subset_list.split(",") if tok.strip()]
    if not tokens:
        raise ValueError("--f_list must specify at least one fold index.")
    folds = [int(tok) for tok in tokens]
    if any(fi < 0 for fi in folds):
        raise ValueError(f"--f_list fold indices must be >= 0, got {folds}.")
    if num_folds is not None and num_folds > 0 and any(fi >= num_folds for fi in folds):
        raise ValueError(f"--f_list fold index out of range [0, {num_folds}): {folds}")
    if len(set(folds)) != len(folds):
        raise ValueError(f"--f_list contains duplicate fold indices: {folds}")
    return folds


def discover_model_checkpoints(
    models_dir, crosses=1, filename="model_best.pth", train_subdir="train"
) -> list[tuple[int, int, str]]:
    """Discover ``(cross, fold, rel_path)`` checkpoints across ``0..crosses-1``.

    Supports both ``f<fold>c<cross>/<train_subdir>/<filename>`` and flat
    ``f<fold>c<cross>/<filename>`` layouts (when ``train_subdir == "train"``),
    without assuming every cross contains the same folds.
    """
    if not os.path.isdir(models_dir):
        return []
    pat = re.compile(r"^f(\d+)c(\d+)$")
    found = []
    for entry in os.listdir(models_dir):
        m = pat.match(entry)
        if not m:
            continue
        fi, ci = int(m.group(1)), int(m.group(2))
        if ci >= crosses:
            continue
        nested = f"{entry}/{train_subdir}/{filename}"
        flat = f"{entry}/{filename}"
        if os.path.isfile(os.path.join(models_dir, nested)):
            found.append((ci, fi, nested))
        elif train_subdir == "train" and os.path.isfile(os.path.join(models_dir, flat)):
            found.append((ci, fi, flat))
    return sorted(found)


def discover_model_folds(
    models_dir, cross=0, filename="model_best.pth", train_subdir="train"
) -> list[int]:
    """Sorted fold indices present for ``cross`` under ``models_dir``."""
    return [
        fi
        for ci, fi, _ in discover_model_checkpoints(
            models_dir, crosses=cross + 1, filename=filename, train_subdir=train_subdir
        )
        if ci == cross
    ]


def select_model_folds(
    models_dir,
    crosses: int = 1,
    num_folds: int | None = None,
    fold_subset_list: str | None = None,
    gcs_models_dir: str | None = None,
    filename: str = "model_best.pth",
) -> list[tuple[str, str]]:
    """Resolve ``[(fold_cross, rel_model_path), ...]`` for scoring wrappers.

    When neither ``fold_subset_list`` nor ``num_folds`` is provided, discovers
    actual ``(cross, fold)`` checkpoints independently across ``0..crosses-1``.
    """
    if crosses <= 0:
        raise ValueError(f"--cross must be > 0, got {crosses}")
    where = gcs_models_dir if gcs_models_dir is not None else models_dir

    if gcs_models_dir is not None:
        from baskerville.helpers import stage_cache

        discovered = stage_cache.discover_model_checkpoints_gcs(
            gcs_models_dir, crosses=crosses, filename=filename
        )
        gcs_map = {(ci, fi): rel for ci, fi, rel in discovered}
    else:
        discovered = None
        gcs_map = None

    if fold_subset_list is None and num_folds is None:
        if discovered is None:
            discovered = discover_model_checkpoints(
                models_dir, crosses=crosses, filename=filename
            )
        selected = [(f"f{fi}c{ci}", rel) for ci, fi, rel in discovered]
        print(f"Found {len(selected)} fold checkpoints")
        if not selected:
            raise ValueError(f"No models found in {where}")
        return selected

    if fold_subset_list is not None:
        fold_index = parse_fold_list(fold_subset_list)
    else:
        if num_folds <= 0:
            raise ValueError(f"--folds must be > 0, got {num_folds}")
        fold_index = list(range(num_folds))

    selected = []
    for ci in range(crosses):
        for fi in fold_index:
            fold_cross = f"f{fi}c{ci}"
            if gcs_map is not None:
                rel = gcs_map.get((ci, fi), f"{fold_cross}/train/{filename}")
            else:
                rel = fold_model_relpath(models_dir, fold_cross, filename=filename)
            selected.append((fold_cross, rel))
    return selected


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
