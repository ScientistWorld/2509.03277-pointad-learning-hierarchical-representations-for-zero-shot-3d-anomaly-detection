#!/bin/bash
set -euo pipefail

# Visible slice: scores every outputs/*.jsonl on the labeled validation categories.
cd "$(dirname "$0")/.."
python -m eval.train.evaluate --data data/procedural_3dad --outputs outputs --out scoring/scores_train.json
