# Mastiff — Pan-mammalian Gene-regulatory State Space Models

Mastiff predicts functional genomics coverage at **16 bp resolution** from
**786 kb** input sequences. Mastiff builds on the Cerberus architecture but
runs the Hydra blocks at 128bp resolution followed by a U-net decoder for
better training speed. Each model replicate has approximately 200M parameters.
Mastiff predicts sequencing coverage for 15 mammals:

| Species    | Tracks |
| ---------- | -----: |
| Human      |   9440 |
| Mouse      |   4001 |
| Rat        |    838 |
| Rabbit     |    682 |
| Macaque    |    450 |
| Chimpanzee |     65 |
| Marmoset   |    174 |
| Horse      |    317 |
| Dog        |    444 |
| Pig        |    813 |
| Fruit bat  |     44 |
| Goat       |     43 |
| Cattle     |    174 |
| Elephant   |     14 |
| Opossum    |    556 |

The full target lists are in `targets_*.txt`. The row
order matches the head outputs. Predictions are in transformed units; invert the
transform with `baskerville.dataset.untransform_preds` and these tables.

Release of the processed training data is pending.

See the [install instructions for Cerberus](../cerberus/README.md#requirements), which are similar for Mastiff.
Finally, see the collection of [notebooks](../../notebooks) for usage examples.

## Model weights

The weights are released under the Apache License 2.0 ([LICENSE](../../LICENSE)).

Mastiff is an ensemble of 6 replicate models, each trained with a different
held-out fold. Each model predicts all 15 species, so `params.json` and the targets
tables are shared by all folds. We additionally release a version of Mastiff fine-tuned
on GTEx splice junction counts in addition to RNA-seq (`params_junction.json`). All model
weights are available in a GCP bucket:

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
# all folds into ./
./download.sh

# specific fold / destination
./download.sh 0 /data/models
```

For best accuracy, average predictions across the 6 folds and across forward
and reverse-complement inputs (`SeqNN.ensemble_rc = True`, or `--rc` in the
scoring scripts).

## Verify your download

After downloading, confirm the weights load and reproduce the published forward
pass. Run `download.sh` from inside this directory (the default) so the weights
land at `models/f<n>c0/model_best.pth`, then:

```sh
python -m baskerville.scripts.hound_verify --family mastiff --allow_legacy
```

For every fold you downloaded, it runs a deterministic GPU forward pass through
both heads. It checks each output against the committed reference using Pearson
r and relative RMSE:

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
