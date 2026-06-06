#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
python -m eval.evaluate \
  --data data/procedural_3dad \
  --predictions "$@" \
  --out scoring/scores.json
