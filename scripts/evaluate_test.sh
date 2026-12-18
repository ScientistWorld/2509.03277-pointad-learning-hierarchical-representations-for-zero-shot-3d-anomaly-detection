#!/bin/bash
set -uo pipefail

# Hidden test: scores every outputs/*.jsonl against eval/test/hidden_labels.json.
# Takes no arguments. Any stale scores file is removed first; a method whose
# predictions are missing or invalid is written with the worst value (0).
cd "$(dirname "$0")/.."
rm -f scoring/scores_test.json
mkdir -p scoring
python -I eval/test/evaluate.py --outputs outputs --labels eval/test/hidden_labels.json --out scoring/scores_test.json
