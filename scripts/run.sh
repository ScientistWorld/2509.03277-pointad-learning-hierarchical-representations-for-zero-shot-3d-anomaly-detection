#!/bin/bash
set -euo pipefail

cd /home/user
POINTAD_EPOCHS=2 \
POINTAD_PLUS_EPOCHS=2 \
BATCH_SIZE=1 \
bash scripts/reproduce.sh
python validate.py --compare
