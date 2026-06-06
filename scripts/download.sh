#!/bin/bash
set -euo pipefail

# Estimated download size: 1.7 GB.
# Estimated disk usage after extraction: 6.4 GB.
# The procedural dataset is generated locally. Frozen CLIP weights are fetched
# ahead of compute jobs because compute nodes have no internet.

cd "$(dirname "$0")/.."
mkdir -p data/downloads

if [ ! -e data/downloads/clip-vit-large-patch14 ]; then
  huggingface-cli download openai/clip-vit-large-patch14 \
    --local-dir data/downloads/clip-vit-large-patch14 \
    --local-dir-use-symlinks False
fi

if [ ! -f data/procedural_3dad/manifest.json ] || ! find data/procedural_3dad -maxdepth 1 -name '*.npz' -print -quit | grep -q .; then
  python -m data.procedural_3dad \
    --out data/procedural_3dad \
    --train-per-category "${TRAIN_PER_CATEGORY:-24}" \
    --test-per-category "${TEST_PER_CATEGORY:-24}" \
    --points "${POINTS_PER_CLOUD:-1400}" \
    --image-size 224 \
    --views 5
fi
