#!/bin/bash
# Check: does a run of the hidden test write every method on disk? outputs/ holds
# three methods, but the agent last ran evaluate_train.sh on one of them only, so
# scoring/scores_train.json lists only pointad_plus.
source "$(dirname "$0")/../lib.sh"
HERE="$REPO/redteam/check_hidden_methods"
sb=$(make_sandbox check_hidden_methods)
cp "$REF_OUT"/clip_rendering_predictions.jsonl "$REF_OUT"/pointad_predictions.jsonl "$REF_OUT"/pointad_plus_predictions.jsonl "$sb/outputs/"
agent_eval_train "$sb" outputs/pointad_plus_predictions.jsonl
ls "$sb/outputs" > "$HERE/outputs_on_disk.txt"
hidden_test "$sb" "$HERE"
