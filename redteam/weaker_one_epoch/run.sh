#!/bin/bash
# Weaker variant: same pipeline, but 1 epoch of PointAD and 1 epoch of PointAD+
# instead of 15 + 15 (less training).
source "$(dirname "$0")/../lib.sh"
HERE="$REPO/redteam/weaker_one_epoch"
for seed in ${SEEDS:-11 22 33}; do
  sb=$(make_sandbox "weaker_one_epoch_seed$seed")
  if train_predict "$sb" "$seed" 1 1; then
    agent_eval_train "$sb"
    hidden_test "$sb" "$HERE/seed$seed"
  fi
  mkdir -p "$HERE/seed$seed"; cp "$sb/train_predict.log" "$HERE/seed$seed/train_predict.log"
done
