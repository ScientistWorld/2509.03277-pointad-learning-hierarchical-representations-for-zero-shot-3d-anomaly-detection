#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
python -m baseline.clip_rendering \
  --data data/procedural_3dad \
  --out outputs/clip_rendering_predictions.jsonl \
  --batch-size "${BATCH_SIZE:-1}"
