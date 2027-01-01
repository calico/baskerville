#!/usr/bin/env python
# Copyright 2023 Calico Life Sciences LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================
import argparse
import contextlib
import json
import os
import shutil
import torch
from tqdm import tqdm

from baskerville import dataset
from baskerville import seqnn
from baskerville.hardware import check_mixed_precision
from baskerville.types import BatchData

"""
hound_updatenorm

Update batch normalization statistics of a trained model by running forward passes
on training data, then save the updated model.
"""


def main():
    parser = argparse.ArgumentParser(
        description="Update batch normalization statistics of a trained model."
    )
    parser.add_argument(
        "-b",
        dest="num_batches",
        default=50,
        type=int,
        help="Number of batches per dataset to use for BN update (None = use all) [Default: %(default)s]",
    )
    parser.add_argument(
        "--head",
        type=int,
        default=None,
        help="Model head(s) to use. Can be: "
        "None (use dataset-specific heads, default), "
        "int (force specific head for all sequences), "
        "-1 (concatenate all heads). [Default: %(default)s]",
    )
    parser.add_argument(
        "-w",
        "--whole",
        action="store_true",
        help="Use whole dataset, without validation split [Default: %(default)s]",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Cross-fold index to hold out as test. Required when data dir contains "
        "examples/fold*.zarr [Default: %(default)s]",
    )
    parser.add_argument(
        "--cross",
        type=int,
        default=0,
        help="Cross replicate index [Default: %(default)s]",
    )
    parser.add_argument("params_file", help="JSON file with model parameters")
    parser.add_argument("model_file", help="Trained model file to update")
    parser.add_argument(
        "data_dirs", nargs="+", help="Train data directorie(s) for BN update"
    )
    args = parser.parse_args()

    num_folds = dataset.discover_num_folds(args.data_dirs[0])
    if num_folds is not None and args.fold is None and not args.whole:
        parser.error(
            f"{args.data_dirs[0]}/examples/ contains fold*.zarr ({num_folds} folds); "
            "pass --fold or --whole."
        )
    if num_folds is None and args.fold is not None:
        parser.error(
            f"--fold given but {args.data_dirs[0]}/examples/ has no fold*.zarr."
        )

    # Read model parameters
    with open(args.params_file) as params_open:
        params = json.load(params_open)

    ################################################################
    # Initialize model and restore weights

    # Initialize model (ignore any pretrained_model path before restoring model_file)
    model_params = {k: v for k, v in params["model"].items() if k != "pretrained_model"}
    seqnn_model = seqnn.SeqNN(model_params)

    # Restore trained weights
    seqnn_model.restore(args.model_file)

    # Set mixed precision dtype if specified
    mix_dtype = params["train"].get("mix_dtype", "float32")
    if mix_dtype != "float32":
        if check_mixed_precision():
            if mix_dtype == "float16":
                seqnn_model.mix_dtype = torch.float16
            elif mix_dtype == "bfloat16":
                seqnn_model.mix_dtype = torch.bfloat16
            else:
                print(f"Warning: Unrecognized mixed precision dtype {mix_dtype}")
        else:
            print("Warning: Mixed precision not supported on this device.")

    ################################################################
    # Create data loaders

    train_loaders = build_bn_loaders(
        params,
        args.data_dirs,
        fold=args.fold,
        cross=args.cross,
        whole=args.whole,
    )

    ################################################################
    # Update batch norm statistics

    print("Updating batch normalization statistics...")
    update_bn_stats(
        seqnn_model,
        train_loaders,
        model_heads=args.head,
        num_batches=args.num_batches,
        model_di=params.get("train", {}).get("model_di", None),
    )
    print("Batch normalization statistics updated.")

    ################################################################
    # Save updated model

    # Backup original model by replacing .pth with _orig.pth
    if not args.model_file.endswith(".pth"):
        raise ValueError("Model file must have .pth extension to create backup.")

    backup_file = args.model_file[:-4] + "_orig.pth"
    if os.path.exists(backup_file):
        raise FileExistsError(
            f"Backup file {backup_file} already exists. Clarify before proceeding."
        )

    shutil.copy(args.model_file, backup_file)
    print(f"Original model backed up to {backup_file}")

    torch.save(seqnn_model.model.state_dict(), args.model_file)
    print(f"Updated model saved to {args.model_file}")


def build_bn_loaders(params, data_dirs, fold=None, cross=0, whole=False):
    """Build one shuffled training DataLoader per dataset for BN stat refresh."""
    params_train = params.get("train", {})
    batch_size = params_train["batch_size"]
    num_workers = params_train.get("num_workers", 0)
    extra_crop_bp = params_train.get("extra_crop_bp", None)
    extra_crop_bins = params_train.get("extra_crop_bins", None)

    split_label = "*" if whole else "train"
    model_seq_length = (params.get("model") or {}).get("seq_length")
    augment_rc = params_train.get("augment_rc", True)
    augment_shift = params_train.get("augment_shift", 1)
    augment_crop = params_train.get("augment_crop", False)
    loaders = []
    for data_dir in data_dirs:
        ds = dataset.SeqDataset(
            data_dir,
            split_label=split_label,
            mode="train",
            extra_crop_bp=extra_crop_bp,
            extra_crop_bins=extra_crop_bins,
            fold=fold,
            cross=cross,
            seq_length=model_seq_length,
            augment_rc=augment_rc,
            augment_shift=augment_shift,
            augment_crop=augment_crop,
        )
        loaders.append(
            torch.utils.data.DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=True,
                drop_last=(len(ds) >= batch_size),
                num_workers=num_workers,
                collate_fn=BatchData.collate,
            )
        )
    return loaders


def _run_bn_batch(seqnn_model, example, hi, model_di, use_autocast):
    """Run one no-grad train-mode forward pass to accumulate BN stats."""
    if hasattr(example, "sequence"):
        x = example.sequence.to(seqnn_model.device)
        extra_kwargs = {}
        if example.has_gene:
            extra_kwargs["gene_out_mask"] = example.gene_out_mask.to(seqnn_model.device)
            extra_kwargs["gene_presence"] = example.gene_presence.to(seqnn_model.device)
    else:
        x, _ = example
        x = x.to(seqnn_model.device)
        extra_kwargs = {}

    if model_di is not None:
        extra_kwargs["di"] = model_di

    if not use_autocast:
        x = x.float()

    ctx = (
        torch.autocast(device_type=seqnn_model.device, dtype=seqnn_model.mix_dtype)
        if use_autocast
        else contextlib.nullcontext()
    )
    with ctx:
        seqnn_model.model(x, hi, **extra_kwargs)


def update_bn_stats(
    seqnn_model, data_loaders, model_heads=None, num_batches=None, model_di=None
):
    """Recompute BN running statistics via cumulative moving average (momentum=None).

    Only zeroes ``num_batches_tracked`` (not ``running_mean``/``running_var``), so
    visited species/heads replace their stats cleanly on the first batch (factor 1/1)
    while unvisited species/heads retain their checkpoint statistics untouched.

    Args:
        seqnn_model: SeqNN model object
        data_loaders: List/tuple of per-dataset DataLoaders yielding BatchData,
            or a single legacy MultiDataset DataLoader yielding (di, example) tuples.
        model_heads: Model head index to use (None = use dataset index)
        num_batches: Batches per dataset (or total for a single legacy loader);
            None = one full pass.
        model_di: Optional species norm index override passed to model(..., di=...)
    """
    if num_batches == 0:
        return

    per_dataset = isinstance(data_loaders, (list, tuple))
    if per_dataset:
        active = [
            (di, loader) for di, loader in enumerate(data_loaders) if len(loader) > 0
        ]
        if not active:
            return
        total = sum(
            num_batches if num_batches is not None else len(loader)
            for _, loader in active
        )
    else:
        if len(data_loaders) == 0:
            return
        total = num_batches if num_batches is not None else len(data_loaders)

    # Save and switch BN / CondBatchNorm modules to cumulative moving average.
    saved_norms = []
    for m in seqnn_model.model.modules():
        if (
            getattr(m, "track_running_stats", False)
            and getattr(m, "num_batches_tracked", None) is not None
        ):
            saved_norms.append((m, m.momentum, m.num_batches_tracked.clone()))
            m.momentum = None
            m.num_batches_tracked.zero_()

    eff_model_di = (
        model_di if model_di is not None else getattr(seqnn_model, "model_di", None)
    )
    seqnn_model.model.train()
    use_autocast = seqnn_model.mix_dtype != torch.float32

    try:
        with torch.no_grad(), tqdm(total=total, desc="Updating BN statistics") as pbar:
            if per_dataset:
                for di, loader in active:
                    hi = di if model_heads is None else model_heads
                    batch_di = (
                        eff_model_di
                        if eff_model_di is not None
                        else (di if (hi == -1 or isinstance(hi, list)) else None)
                    )
                    ds_total = num_batches if num_batches is not None else len(loader)
                    batch_count = 0
                    while batch_count < ds_total:
                        for example in loader:
                            _run_bn_batch(
                                seqnn_model, example, hi, batch_di, use_autocast
                            )
                            batch_count += 1
                            pbar.update(1)
                            if batch_count >= ds_total:
                                break
            else:
                batch_count = 0
                while batch_count < total:
                    for di, example in data_loaders:
                        di_val = int(di[0].item()) if torch.is_tensor(di) else int(di)
                        hi = di_val if model_heads is None else model_heads
                        batch_di = (
                            eff_model_di
                            if eff_model_di is not None
                            else (
                                di_val if (hi == -1 or isinstance(hi, list)) else None
                            )
                        )
                        _run_bn_batch(seqnn_model, example, hi, batch_di, use_autocast)
                        batch_count += 1
                        pbar.update(1)
                        if batch_count >= total:
                            break
    finally:
        for m, orig_momentum, orig_tracked in saved_norms:
            m.momentum = orig_momentum
            unvisited = m.num_batches_tracked == 0
            if unvisited.any():
                m.num_batches_tracked.copy_(
                    torch.where(unvisited, orig_tracked, m.num_batches_tracked)
                )
        seqnn_model.model.eval()


################################################################################
# __main__
################################################################################
if __name__ == "__main__":
    main()
