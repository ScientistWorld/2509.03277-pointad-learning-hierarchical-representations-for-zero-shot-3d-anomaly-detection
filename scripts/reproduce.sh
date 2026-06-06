#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
python -m data.procedural_3dad \
  --out data/procedural_3dad \
  --train-per-category "${TRAIN_PER_CATEGORY:-24}" \
  --test-per-category "${TEST_PER_CATEGORY:-24}" \
  --points "${POINTS_PER_CLOUD:-1400}" \
  --image-size 224 \
  --views 5

scripts/baseline.sh
scripts/method.sh
scripts/evaluate.sh \
  outputs/clip_rendering_predictions.jsonl \
  outputs/pointad_predictions.jsonl \
  outputs/pointad_plus_predictions.jsonl
