#!/bin/bash
set -euo pipefail

cd /home/user
TRAIN_PER_CATEGORY=6 \
TEST_PER_CATEGORY=6 \
POINTS_PER_CLOUD=600 \
POINTAD_EPOCHS=2 \
POINTAD_PLUS_EPOCHS=2 \
BATCH_SIZE=1 \
bash scripts/reproduce.sh
python validate.py --compare
