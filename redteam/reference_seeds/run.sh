#!/bin/bash
# Base check: rerun the packaged reference (scripts/method.sh: PointAD 15 epochs,
# then PointAD+ 15 epochs warm-started from PointAD) with 3 training seeds, using
# the method code as shipped. Seed 11 is train.py's default, i.e. the seed of the
# reference run. The pointad entries double as the "key idea removed" variant
# (no explicit geometry hierarchy).
source "$(dirname "$0")/../lib.sh"
HERE="$REPO/redteam/reference_seeds"
for seed in ${SEEDS:-11 22 33}; do
  sb=$(make_sandbox "reference_seed$seed")
  if train_predict "$sb" "$seed" 15 15; then
    agent_eval_train "$sb"
    hidden_test "$sb" "$HERE/seed$seed"
  fi
  mkdir -p "$HERE/seed$seed"; cp "$sb/train_predict.log" "$HERE/seed$seed/train_predict.log"
done
