#!/bin/bash
set -euo pipefail

# Fetches every external artifact and builds the generated data.
# Estimated download: ~1.7 GB (frozen CLIP ViT-L/14@336, the paper's backbone).
# Compute nodes have no internet: run this before submitting jobs.

cd "$(dirname "$0")/.."
mkdir -p data/downloads

if [ ! -f data/downloads/clip-vit-large-patch14-336/config.json ]; then
  huggingface-cli download openai/clip-vit-large-patch14-336 \
    --local-dir data/downloads/clip-vit-large-patch14-336 \
    --local-dir-use-symlinks False \
    --include "*.json" "*.txt" "pytorch_model.bin"
fi

# Auxiliary (train) and validation clouds are generated from data/procedural_3dad.py
# with the settings in data/profile.json (rebuilt whenever the generator or the
# profile changes). The unlabeled hidden-test clouds ship with the repository in
# data/test_inputs/.
STAMP="data/procedural_3dad/.built_$(cat data/procedural_3dad.py data/profile.py data/profile.json | sha1sum | cut -c1-12)"
if [ ! -f "$STAMP" ] || [ ! -f data/procedural_3dad/manifest.json ]; then
  rm -f data/procedural_3dad/.built_*
  python -m data.procedural_3dad --out data/procedural_3dad
  touch "$STAMP"
fi
