#!/bin/sh
#
# Download Mastiff PyTorch model weights from the public GCS bucket.
# No Google account or gcloud required -- just curl.
#
# Usage: ./download.sh [FOLD|all] [DEST_DIR]
#
#   FOLD     [int], or "all"          (default: all)
#   DEST_DIR where to write         (default: current dir)
#
# The pretrained model weights land at:
#   DEST_DIR/models/f<FOLD>c0/model_best.pth
#   DEST_DIR/models/LICENSE
#
# The junction-tuned model weights land at:
#   DEST_DIR/models_junction/f<FOLD>c0/model_best.pth
#   DEST_DIR/models_junction/LICENSE

set -eu

FOLD="${1:-all}"
DEST="${2:-.}"

if [ "$FOLD" = "all" ]; then
  FOLDS="0 1 2 3 13 14"
else
  FOLDS="$FOLD"
fi


BASE="https://storage.googleapis.com/seqnn-share/mastiff/models"
MODELDIR="$DEST/models"

mkdir -p "$MODELDIR"

for f in $FOLDS; do
  outdir="$MODELDIR/f${f}c0"
  mkdir -p "$outdir"
  echo ">> $BASE/f${f}c0/model_best.pth"
  curl -fL --retry 3 -o "$outdir/model_best.pth" "$BASE/f${f}c0/model_best.pth"
done

curl -fL --retry 3 -o "$MODELDIR/LICENSE" "$BASE/LICENSE"

echo "done -> $MODELDIR/"



BASE="https://storage.googleapis.com/seqnn-share/mastiff/models_junction"
MODELDIR="$DEST/models_junction"

mkdir -p "$MODELDIR"

for f in $FOLDS; do
  outdir="$MODELDIR/f${f}c0"
  mkdir -p "$outdir"
  echo ">> $BASE/f${f}c0/model_best.pth"
  curl -fL --retry 3 -o "$outdir/model_best.pth" "$BASE/f${f}c0/model_best.pth"
done

curl -fL --retry 3 -o "$MODELDIR/LICENSE" "$BASE/LICENSE"

echo "done -> $MODELDIR/"
