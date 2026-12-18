#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
python -m baseline.clip_rendering --out outputs/clip_rendering_predictions.jsonl
