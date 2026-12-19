#!/bin/bash
# Hardening protocol on the committed data profile (data/profile.json), ending
# with the end-to-end reference reproduction (scripts/reproduce.sh):
#   hidden test + visible splits from final code, CLIP baseline, PointAD and
#   PointAD+ for seeds 11/22/33, weaker and better variants, hand-written rules
#   and the memory bank, shortcut attempts through scripts/evaluate_test.sh,
#   then scripts/reproduce.sh (outputs/ and scoring/scores*.json from the
#   reference runs alone). Results: redteam/hardening/final/.
# SWEEP=1 first re-runs the profile calibration sweep (redteam/hardening/sweep.sh),
# which rewrites data/profile.json with the selected profile.
# For the reference alone: bash scripts/reproduce.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
nvidia-smi -L || true
if [ "${SWEEP:-0}" = "1" ]; then
  PROFILES=${PROFILES:-"B80 E80 G80"} bash redteam/hardening/sweep.sh
fi
bash redteam/hardening/final.sh
