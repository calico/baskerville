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
"""
hound_export_genomic

Export the genomic model from a joint MPRA + genomic checkpoint, so that it
loads with a genomic-only params file (e.g. the params the joint model was
initialized from).

The MPRA head is dropped. With --norm_group G, per-group norm layers
(norm_type "batch_sp") keep only group G, stored under the single-set names
the genomic params expect. The result is reloaded strictly as a check.
"""
import argparse
import json

import torch

from baskerville import seqnn

PRETRAINED_KEYS = (
    "pretrained_model",
    "pretrained_model_trunk_only",
    "pretrained_model_strict",
    "pretrained_model_copy_norm_groups",
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[1])
    parser.add_argument("joint_model", help="Joint model checkpoint (.pth)")
    parser.add_argument("genomic_params", help="Genomic-only params file")
    parser.add_argument("out_model", help="Output genomic checkpoint (.pth)")
    parser.add_argument(
        "--norm_group",
        type=int,
        default=None,
        help="Norm group to keep from per-group norm layers [Default: none]",
    )
    args = parser.parse_args(argv)

    # genomic model, architecture only
    with open(args.genomic_params) as params_open:
        params_model = json.load(params_open)["model"]
    for key in PRETRAINED_KEYS:
        params_model.pop(key, None)
    model = seqnn.SeqNN(params_model)
    model.set_device("cpu")
    target_keys = model.model.state_dict().keys()

    joint = torch.load(args.joint_model, map_location="cpu")
    joint = {k.replace("_orig_mod.", ""): v for k, v in joint.items()}

    genomic, used = {}, set()
    for key in target_keys:
        source = key
        if key not in joint:
            # single-set norm entry <norm>.layer.<name> <- <norm>.layers.<G>.<name>
            prefix, sep, name = key.rpartition(".layer.")
            source = f"{prefix}.layers.{args.norm_group}.{name}"
            if not (sep and args.norm_group is not None and source in joint):
                raise ValueError(f"{args.joint_model} has no entry for {key}.")
        genomic[key] = joint[source]
        used.add(source)

    dropped = sorted(set(joint) - used)
    print(f"Kept {len(genomic)} entries; dropped {len(dropped)}:")
    for prefix in sorted({k.rsplit(".", 1)[0] for k in dropped}):
        print(f"  {prefix}.*")

    torch.save(genomic, args.out_model)
    model.restore(args.out_model, strict=True)
    print(f"Wrote {args.out_model}; strict reload with {args.genomic_params} OK.")


if __name__ == "__main__":
    main()
