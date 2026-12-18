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

# Auxiliary (train) and validation clouds are generated from data/procedural_3dad.py.
# The unlabeled hidden-test clouds ship with the repository in data/test_inputs/.
if [ ! -f data/procedural_3dad/manifest.json ]; then
  python -m data.procedural_3dad --out data/procedural_3dad
fi
