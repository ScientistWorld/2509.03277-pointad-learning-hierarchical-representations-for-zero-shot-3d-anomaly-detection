#!/bin/bash
set -euo pipefail

cd /home/user
POINTAD_EPOCHS=15 \
POINTAD_PLUS_EPOCHS=15 \
BATCH_SIZE=1 \
bash scripts/reproduce.sh
python validate.py --compare
