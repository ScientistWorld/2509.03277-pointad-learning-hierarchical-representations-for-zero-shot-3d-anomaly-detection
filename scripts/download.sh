#!/bin/bash
set -euo pipefail

# Estimated download size: 1.7 GB.
# Estimated disk usage after extraction: 6.4 GB.
# The procedural dataset is generated locally. Frozen CLIP weights are fetched
# ahead of compute jobs because compute nodes have no internet.

cd /home/user
mkdir -p data/downloads

if [ ! -e data/downloads/clip-vit-large-patch14 ]; then
  huggingface-cli download openai/clip-vit-large-patch14 \
    --local-dir data/downloads/clip-vit-large-patch14 \
    --local-dir-use-symlinks False
fi
