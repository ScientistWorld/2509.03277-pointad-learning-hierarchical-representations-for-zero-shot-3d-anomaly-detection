#!/bin/bash
set -euo pipefail

# Canonical scores.json: the labeled validation categories (same scorer as evaluate_train.sh).
cd "$(dirname "$0")/.."
python -m eval.train.evaluate --data data/procedural_3dad --outputs outputs --out scoring/scores.json
