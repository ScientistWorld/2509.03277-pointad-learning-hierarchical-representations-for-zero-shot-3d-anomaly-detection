#!/bin/bash
set -euo pipefail

# End-to-end reference reproduction: data, CLIP+Rendering baseline, PointAD and
# PointAD+ (seed 11), and all score files.
cd "$(dirname "$0")/.."
bash scripts/download.sh
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
