#!/bin/bash
set -euo pipefail

cd /home/user
POINTAD_EPOCHS=8 \
POINTAD_PLUS_EPOCHS=8 \
BATCH_SIZE=1 \
bash scripts/reproduce.sh
python validate.py --compare
