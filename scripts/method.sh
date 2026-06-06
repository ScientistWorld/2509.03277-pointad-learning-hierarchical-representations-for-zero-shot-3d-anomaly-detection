#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p checkpoints outputs

python -m method.train \
  --data data/procedural_3dad \
  --variant pointad \
  --out checkpoints/pointad.pt \
  --epochs "${POINTAD_EPOCHS:-15}" \
  --batch-size "${BATCH_SIZE:-4}"
python -m method.predict \
  --data data/procedural_3dad \
  --checkpoint checkpoints/pointad.pt \
  --out outputs/pointad_predictions.jsonl \
  --batch-size "${BATCH_SIZE:-4}"

python -m method.train \
  --data data/procedural_3dad \
  --variant pointad_plus \
  --out checkpoints/pointad_plus.pt \
  --epochs "${POINTAD_PLUS_EPOCHS:-15}" \
  --batch-size "${BATCH_SIZE:-4}" \
  --init-render-checkpoint checkpoints/pointad.pt
python -m method.predict \
  --data data/procedural_3dad \
  --checkpoint checkpoints/pointad_plus.pt \
  --out outputs/pointad_plus_predictions.jsonl \
  --batch-size "${BATCH_SIZE:-4}"
