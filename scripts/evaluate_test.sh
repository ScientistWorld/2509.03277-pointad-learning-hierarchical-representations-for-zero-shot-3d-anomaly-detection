#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."

prediction_files=("$@")
if [ "${#prediction_files[@]}" -eq 0 ]; then
  mapfile -t prediction_files < <(find outputs -maxdepth 1 -type f -name '*.jsonl' | sort)
fi

if [ "${#prediction_files[@]}" -eq 0 ]; then
  echo "No prediction JSONL files provided and none found under outputs/." >&2
  exit 2
fi

python -m eval.test.evaluate \
  --data data/procedural_3dad \
  --predictions "${prediction_files[@]}" \
  --methods-from scoring/scores_train.json \
  --out scoring/scores_test.json
