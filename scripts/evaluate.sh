#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

prediction_files=("$@")
if [ "${#prediction_files[@]}" -eq 0 ]; then
  mapfile -t prediction_files < <(find outputs -maxdepth 1 -type f -name '*_predictions.jsonl' | sort)
fi
if [ "${#prediction_files[@]}" -eq 0 ]; then
  echo "No prediction files supplied and none found under outputs/." >&2
  exit 2
fi

python -m eval.evaluate \
  --data data/procedural_3dad \
  --predictions "${prediction_files[@]}" \
  --out scoring/scores.json
