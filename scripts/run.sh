#!/bin/bash
# Hardening job B:
#  1. calibration sweep of the substitute-data profile on the visible (val)
#     categories (redteam/hardening/sweep.sh -> data/profile.json);
#  2. if a profile passes (PointAD+ beats the CLIP baseline, the hand-written
#     rules and the memory bank on val), the final protocol
#     (redteam/hardening/final.sh): hidden test from final code, reference
#     seeds, weaker/better variants, rules, shortcuts through the grader, and
#     at the end the end-to-end reference reproduction (scripts/reproduce.sh).
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
nvidia-smi -L || true
nproc || true
bash redteam/hardening/sweep.sh
CHOSEN=$(cat tmp/sweep/chosen.txt 2>/dev/null || echo NONE)
if [ "$CHOSEN" = "NONE" ]; then
  echo "no profile passed the val check; stopping before the final protocol"
  exit 0
fi
bash redteam/hardening/final.sh
