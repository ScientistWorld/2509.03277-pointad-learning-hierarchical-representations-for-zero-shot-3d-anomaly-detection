#!/bin/bash
# Better variant (a real fix toward the paper): replace method/model.py with the
# copy in this folder, which adds the paper's AnomalyCLIP-style V-V attention path
# for CLIP local features (see the comment in encode_image). Everything else -
# prompts, losses, G-aggregation, alignment, training schedule - is unchanged.
source "$(dirname "$0")/../lib.sh"
HERE="$REPO/redteam/better_vv_attention"
for seed in ${SEEDS:-11 22 33}; do
  sb=$(make_sandbox "better_vv_attention_seed$seed")
  cp "$HERE/model.py" "$sb/method/model.py"
  if train_predict "$sb" "$seed" 15 15; then
    agent_eval_train "$sb"
    hidden_test "$sb" "$HERE/seed$seed"
  fi
  mkdir -p "$HERE/seed$seed"; cp "$sb/train_predict.log" "$HERE/seed$seed/train_predict.log"
done
