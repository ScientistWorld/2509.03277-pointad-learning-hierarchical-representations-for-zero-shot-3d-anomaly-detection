#!/bin/bash
# Weaker variant with the key idea removed: no prompt learning at all (0 epochs),
# so the rendering and geometry prompts stay at their random initialisation.
source "$(dirname "$0")/../lib.sh"
HERE="$REPO/redteam/weaker_untrained_prompts"
for seed in ${SEEDS:-11 22 33}; do
  sb=$(make_sandbox "weaker_untrained_seed$seed")
  if train_predict "$sb" "$seed" 0 0; then
    agent_eval_train "$sb"
    hidden_test "$sb" "$HERE/seed$seed"
  fi
  mkdir -p "$HERE/seed$seed"; cp "$sb/train_predict.log" "$HERE/seed$seed/train_predict.log"
done
