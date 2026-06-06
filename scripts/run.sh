#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
scripts/baseline.sh
scripts/method.sh
bash scripts/evaluate.sh \
  outputs/clip_rendering_predictions.jsonl \
  outputs/pointad_predictions.jsonl \
  outputs/pointad_plus_predictions.jsonl
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
