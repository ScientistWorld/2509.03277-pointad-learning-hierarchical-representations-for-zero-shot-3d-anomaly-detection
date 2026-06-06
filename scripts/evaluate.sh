#!/bin/bash
set -euo pipefail

cd /home/user
python -m eval.evaluate \
  --data data/procedural_3dad \
  --predictions "$@" \
  --out scoring/scores.json
