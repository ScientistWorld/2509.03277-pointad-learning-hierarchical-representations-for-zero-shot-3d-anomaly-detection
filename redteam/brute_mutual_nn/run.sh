#!/bin/bash
# Brute-force check: training-free, CLIP-free mutual nearest-neighbour scoring
# against the other unlabeled test clouds of the same category. Uses no labels,
# but is the target-category memory bank the zero-shot method exists to avoid
# (and that scoring/DIRECTION.md rules out).
source "$(dirname "$0")/../lib.sh"
HERE="$REPO/redteam/brute_mutual_nn"
sb=$(make_sandbox brute_mutual_nn)
( cd "$sb" && $PY "$HERE/predict.py" )
agent_eval_train "$sb"
hidden_test "$sb" "$HERE"
