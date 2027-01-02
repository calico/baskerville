# Mastiff — Pan-mammalian Gene-regulatory State Space Models

<img src="mastiff_logo.png" width="200" />

Mastiff predicts functional genomics coverage at **16 bp resolution** from
**786 kb** input sequences. Mastiff builds on the Cerberus architecture but
runs the Hydra blocks at 128 bp resolution followed by a U-Net decoder for
better training speed. Each model replicate has approximately 200M parameters.
Mastiff predicts sequencing coverage for 15 mammals (pass `--head <Head>` to
`hound_eval`, `hound_snp_folds`, `hound_ism_*`, and `hound_grad`):

| Head | Species        | Assembly    | Tracks | Targets file           |
| ---: | -------------- | ----------- | -----: | ---------------------- |
|    0 | Human          | hg38        |   9440 | `targets_human.txt`    |
|    1 | Mouse          | mm10        |   4001 | `targets_mouse.txt`    |
|    2 | Goat           | ARS1.2      |     43 | `targets_goat.txt`     |
|    3 | Cattle         | bosTau9     |    174 | `targets_cattle.txt`   |
|    4 | Marmoset       | calJac4     |    174 | `targets_marmoset.txt` |
|    5 | Dog            | canFam6     |    444 | `targets_dog.txt`      |
|    6 | Rat            | GRCr8       |    838 | `targets_rat.txt`      |
|    7 | Elephant       | mEleMax1    |     14 | `targets_elephant.txt` |
|    8 | Opossum        | mMonDom1    |    556 | `targets_opossum.txt`  |
|    9 | Rhesus macaque | Mmul_10     |    450 | `targets_rhesus.txt`   |
|   10 | Rabbit         | mOryCun1.1  |    682 | `targets_rabbit.txt`   |
|   11 | Chimpanzee     | mPanTro3    |     65 | `targets_chimp.txt`    |
|   12 | Fruit bat      | mRouAeg1    |     44 | `targets_fruitbat.txt` |
|   13 | Pig            | Sscrofa11.1 |    813 | `targets_pig.txt`      |
|   14 | Horse          | TB-T2T      |    317 | `targets_horse.txt`    |
|      | **Total**      |             |  18055 |                        |

We additionally release a human-only GTEx splice-junction fine-tune
(`params_junction.json`, `targets_human_junction.txt`, `--head 0`, 445 tracks:
356 split-read donor and acceptor junction tracks plus 89 RNA-seq tracks).

The full target lists are in `targets_*.txt`. The row
order matches the head outputs. Predictions are in transformed units; invert the
transform with `baskerville.dataset.untransform_preds` and these tables.

Release of the processed training data is pending.

See the [install instructions for Cerberus](../cerberus/README.md#requirements), which are similar for Mastiff.
Finally, see the collection of [notebooks](../../notebooks) for usage examples.

## Model weights

The weights are released under the Apache License 2.0 ([LICENSE](../../LICENSE)).

Mastiff is an ensemble of 6 replicate models (folds `0, 1, 2, 3, 13, 14`), each
trained with a different held-out fold. Each base model predicts all 15 species,
so `params.json` and the targets tables are shared by all folds. The GTEx
splice-junction fine-tune (`params_junction.json`) shares the same 6 folds. All
model weights are available in a GCP bucket:

```
gs://seqnn-share/mastiff/models/params.json
gs://seqnn-share/mastiff/models/targets_*.txt
gs://seqnn-share/mastiff/models/f*c0/model_best.pth
gs://seqnn-share/mastiff/models_junction/params_junction.json
gs://seqnn-share/mastiff/models_junction/targets_human_junction.txt
gs://seqnn-share/mastiff/models_junction/f*c0/model_best.pth
```

The model weights can be obtained by using the download script (requires only `curl`):

```sh
# all folds (base + junction) into ./
./download.sh

# base 15-species models only
./download.sh all . base

# junction fine-tune only
./download.sh all . junction

# specific fold / destination
./download.sh 0 /data/models
```

For best accuracy, average predictions across the 6 folds and across forward
and reverse-complement inputs (`--rc` in the scoring scripts, or in Python set
both `model.strand_pair = dataset.strand_pair_indices(targets_df)` and
`model.ensemble_rc = True` so stranded tracks are swapped when reversing).

## Verify your download

After downloading, confirm the base 15-species model weights under `models/`
load and reproduce the published forward pass. Run `download.sh` from inside
this directory (the default) so the weights land at
`models/f<n>c0/model_best.pth`, then:

```sh
python -m baskerville.scripts.hound_verify --family mastiff
```

For every downloaded base fold, it runs a deterministic GPU forward pass through
the human and mouse heads (`params.json`). It checks each output against the
committed reference using Pearson r and relative RMSE (`models_junction/` is not
verified separately):

```
verify: 100%|████████████████████| 12/12 [01:15<00:00]

family       species fold           r    rmse_rel  result
-------------------------------------------------------
mastiff      human   f0      1.000000   0.000e+00  PASS
mastiff      human   f1      1.000000   0.000e+00  PASS
mastiff      human   f2      1.000000   0.000e+00  PASS
mastiff      human   f3      1.000000   0.000e+00  PASS
mastiff      human   f13     1.000000   0.000e+00  PASS
mastiff      human   f14     1.000000   0.000e+00  PASS
mastiff      mouse   f0      1.000000   0.000e+00  PASS
mastiff      mouse   f1      1.000000   0.000e+00  PASS
mastiff      mouse   f2      1.000000   0.000e+00  PASS
mastiff      mouse   f3      1.000000   0.000e+00  PASS
mastiff      mouse   f13     1.000000   0.000e+00  PASS
mastiff      mouse   f14     1.000000   0.000e+00  PASS
-------------------------------------------------------
PASS
```

With other GPUs or library versions the relative RMSE is small but not zero (about 1e-6 on an RTX 4090),
well inside the 1e-3 gate.

A `FAIL` or `ERROR` means one of two things: the downloaded `model_best.pth` is
corrupt or incomplete, or the code no longer matches the published architecture.
If you have not downloaded any weights, the same command checks the architecture
itself. The exit code is non-zero on any failure.
