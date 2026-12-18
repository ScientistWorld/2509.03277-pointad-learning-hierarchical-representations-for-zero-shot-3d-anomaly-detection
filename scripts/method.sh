#!/bin/bash
set -euo pipefail

# PointAD (rendering layer only) and PointAD+ (rendering + geometry layers),
# each trained for 15 epochs on the auxiliary categories, then run on the
# validation and hidden-test clouds.
cd "$(dirname "$0")/.."
mkdir -p checkpoints outputs
export CUBLAS_WORKSPACE_CONFIG=:4096:8
SEED="${SEED:-11}"

python -m method.train --variant pointad --out checkpoints/pointad.pt --seed "$SEED" --epochs "${EPOCHS:-15}"
python -m method.predict --checkpoint checkpoints/pointad.pt --out outputs/pointad_predictions.jsonl

python -m method.train --variant pointad_plus --out checkpoints/pointad_plus.pt --seed "$SEED" --epochs "${EPOCHS:-15}"
python -m method.predict --checkpoint checkpoints/pointad_plus.pt --out outputs/pointad_plus_predictions.jsonl
