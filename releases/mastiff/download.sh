#!/bin/sh
#
# Download Mastiff PyTorch model weights from the public GCS bucket.
# No Google account or gcloud required -- just curl.
#
# Usage: ./download.sh [FOLD|all] [DEST_DIR] [base|junction|all]
#
#   FOLD     0, 1, 2, 3, 13, 14, or "all"   (default: all)
#   DEST_DIR where to write                 (default: current dir)
#   VARIANT  base, junction, or all         (default: all)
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
VARIANT="${3:-all}"

case "$VARIANT" in
  base | junction | all) ;;
  *)
    echo "Usage: $0 [FOLD|all] [DEST_DIR] [base|junction|all]" >&2
    exit 2
    ;;
esac

if [ "$FOLD" = "all" ]; then
  FOLDS="0 1 2 3 13 14"
else
  FOLDS="$(printf '%s' "$FOLD" | tr ',' ' ')"
fi

download_file() {
  url="$1"
  dest="$2"
  tmp="${dest}.tmp.$$"
  trap 'rm -f "$tmp"' EXIT INT TERM
  echo ">> $url"
  curl -fL --retry 3 -o "$tmp" "$url"
  mv -f "$tmp" "$dest"
  trap - EXIT INT TERM
}

download_variant() {
  subdir="$1"
  base="https://storage.googleapis.com/seqnn-share/mastiff/$subdir"
  modeldir="$DEST/$subdir"

  mkdir -p "$modeldir"
  for f in $FOLDS; do
    outdir="$modeldir/f${f}c0"
    mkdir -p "$outdir"
    download_file "$base/f${f}c0/model_best.pth" "$outdir/model_best.pth"
  done
  download_file "$base/LICENSE" "$modeldir/LICENSE"
  echo "done -> $modeldir/"
}

if [ "$VARIANT" = "base" ] || [ "$VARIANT" = "all" ]; then
  download_variant models
fi

if [ "$VARIANT" = "junction" ] || [ "$VARIANT" = "all" ]; then
  download_variant models_junction
fi
