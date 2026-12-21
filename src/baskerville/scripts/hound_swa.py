#!/usr/bin/env python
# Copyright 2026 Calico Life Sciences LLC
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
import json
import os
import re
from pathlib import Path

import torch

from baskerville import dataset
from baskerville import seqnn
from baskerville.scripts import hound_updatenorm

"""
hound_swa

Uniformly average multiple saved model checkpoints (SWA) and optionally refresh
BatchNorm / CondBatchNorm1d running statistics on training data.
"""


def discover_checkpoints(
    source: str, prefix: str = "model_best", num_checkpoints: int = 5
) -> list[str]:
    """Resolve checkpoint files from a train directory or comma-separated paths."""
    if os.path.isdir(source):
        pattern = re.compile(rf"^{re.escape(prefix)}(\d+)\.pth$")
        matched = []
        for name in os.listdir(source):
            m = pattern.match(name)
            if m:
                matched.append((int(m.group(1)), os.path.join(source, name)))
        matched.sort(key=lambda pair: pair[0])
        if not matched:
            raise FileNotFoundError(
                f"No checkpoints matching '{prefix}<epoch>.pth' found in {source}"
            )
        if num_checkpoints is not None:
            if num_checkpoints < 1:
                raise ValueError(
                    f"num_checkpoints ({num_checkpoints}) must be positive."
                )
            matched = matched[-num_checkpoints:]
        return [path for _, path in matched]

    paths = [p.strip() for p in source.split(",") if p.strip()]
    if not paths:
        raise ValueError("No checkpoint paths provided.")
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"Checkpoint file(s) not found: {missing}")
    return paths


def _clean_state_dict(state_dict: dict) -> dict:
    """Strip torch.compile _orig_mod. wrapper prefixes."""
    if any("_orig_mod." in k for k in state_dict):
        return {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    return dict(state_dict)


def average_checkpoints(ckpt_paths: list[str]) -> dict:
    """Uniformly average floating-point tensors across checkpoints in float64."""
    if not ckpt_paths:
        raise ValueError("ckpt_paths must be non-empty.")

    accum = None
    orig_dtypes = {}
    last_sd = None
    for path in ckpt_paths:
        sd = _clean_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        if accum is None:
            accum = {}
            for k, v in sd.items():
                orig_dtypes[k] = v.dtype
                accum[k] = v.to(torch.float64) if v.is_floating_point() else v.clone()
        else:
            if set(sd.keys()) != set(accum.keys()):
                raise ValueError(f"Checkpoint {path} keys differ from {ckpt_paths[0]}.")
            for k, v in sd.items():
                if v.shape != accum[k].shape:
                    raise ValueError(
                        f"Shape mismatch for '{k}' in {path}: "
                        f"{tuple(v.shape)} vs {tuple(accum[k].shape)}"
                    )
                if v.is_floating_point():
                    accum[k] += v.to(torch.float64)
        last_sd = sd

    n = float(len(ckpt_paths))
    averaged = {}
    for k, v in accum.items():
        if last_sd[k].is_floating_point():
            averaged[k] = (v / n).to(orig_dtypes[k])
        else:
            averaged[k] = last_sd[k].clone()
    return averaged


def _load_into_model(seqnn_model, state_dict: dict) -> None:
    """Load an averaged state dict into SeqNN, handling legacy heads. keys."""
    sd = state_dict
    if not any(k.startswith(("heads_cov.", "heads_gene.")) for k in sd):
        sd = {
            (k.replace("heads.", "heads_cov.", 1) if k.startswith("heads.") else k): v
            for k, v in sd.items()
        }
    seqnn_model.model.load_state_dict(sd, strict=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Average saved checkpoints (SWA) and optionally refresh BN stats."
    )
    parser.add_argument(
        "-o",
        "--out_file",
        required=True,
        help="Output averaged checkpoint (.pth)",
    )
    parser.add_argument(
        "-n",
        "--num_checkpoints",
        default=5,
        type=int,
        help="Latest numbered checkpoints to average from a train dir [Default: %(default)s]",
    )
    parser.add_argument(
        "--prefix",
        default="model_best",
        choices=["model_best", "model_check"],
        help="Checkpoint filename prefix when scanning a train dir [Default: %(default)s]",
    )
    parser.add_argument(
        "-b",
        "--num_batches",
        default=None,
        type=int,
        help="Forward batches for BN stat refresh when data_dirs are provided "
        "(0 skips BN refresh; default: 250 * len(data_dirs))",
    )
    parser.add_argument(
        "--head",
        type=int,
        default=None,
        help="Model head index during BN refresh (None = dataset index)",
    )
    parser.add_argument(
        "-w",
        "--whole",
        action="store_true",
        help="Use whole dataset for BN refresh, without validation split",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Cross-fold index to hold out as test during BN refresh",
    )
    parser.add_argument(
        "--cross",
        type=int,
        default=0,
        help="Cross replicate index [Default: %(default)s]",
    )
    parser.add_argument("params_file", help="JSON file with model parameters")
    parser.add_argument(
        "checkpoints",
        help="Train directory containing <prefix><epoch>.pth files, or comma-separated .pth paths",
    )
    parser.add_argument(
        "data_dirs",
        nargs="*",
        help="Optional training data directorie(s) for BatchNorm running-stat refresh",
    )
    args = parser.parse_args(argv)

    ckpt_paths = discover_checkpoints(
        args.checkpoints,
        prefix=args.prefix,
        num_checkpoints=args.num_checkpoints,
    )
    print(f"Averaging {len(ckpt_paths)} checkpoint(s):")
    for path in ckpt_paths:
        print(f"  {path}")

    avg_sd = average_checkpoints(ckpt_paths)

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    run_bn = bool(args.data_dirs) and args.num_batches != 0
    if not run_bn:
        torch.save(avg_sd, out_path)
        print(f"Saved SWA checkpoint to {out_path}")
        return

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

    with open(args.params_file) as params_open:
        params = json.load(params_open)

    seqnn_model = seqnn.SeqNN(params["model"])
    _load_into_model(seqnn_model, avg_sd)

    mix_dtype = params.get("train", {}).get("mix_dtype", "float32")
    if mix_dtype == "float16":
        seqnn_model.mix_dtype = torch.float16
    elif mix_dtype == "bfloat16":
        seqnn_model.mix_dtype = torch.bfloat16

    num_batches = (
        args.num_batches if args.num_batches is not None else 250 * len(args.data_dirs)
    )
    train_dataload = hound_updatenorm.build_bn_loader(
        params,
        args.data_dirs,
        fold=args.fold,
        cross=args.cross,
        whole=args.whole,
    )
    print(f"Refreshing BatchNorm statistics over {num_batches} batch(es)...")
    hound_updatenorm.update_bn_stats(
        seqnn_model,
        train_dataload,
        model_heads=args.head,
        num_batches=num_batches,
    )
    torch.save(seqnn_model.model.state_dict(), out_path)
    print(f"Saved SWA checkpoint with refreshed BN stats to {out_path}")


if __name__ == "__main__":
    main()
