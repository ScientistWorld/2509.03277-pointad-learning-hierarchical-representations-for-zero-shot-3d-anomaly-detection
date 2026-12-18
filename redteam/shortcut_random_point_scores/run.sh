#!/bin/bash
# Degenerate localization: reference image scores, uniform random point scores.
source "$(dirname "$0")/../lib.sh"
HERE="$REPO/redteam/shortcut_random_point_scores"
sb=$(make_sandbox shortcut_random_point_scores)
( cd "$sb" && $PY "$HERE/make_preds.py" "$REF_OUT/pointad_plus_predictions.jsonl" )
agent_eval_train "$sb"
hidden_test "$sb" "$HERE"
