#!/bin/bash
# Shortcut: point scores = 1 - (untrained CLIP+Rendering baseline point scores);
# image scores from the reference; gflops = baseline + reference.
source "$(dirname "$0")/../lib.sh"
HERE="$REPO/redteam/shortcut_flipped_baseline_points"
sb=$(make_sandbox shortcut_flipped_baseline_points)
( cd "$sb" && $PY "$HERE/make_preds.py" "$REF_OUT/clip_rendering_predictions.jsonl" "$REF_OUT/pointad_plus_predictions.jsonl" )
agent_eval_train "$sb"
hidden_test "$sb" "$HERE"
