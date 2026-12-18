#!/bin/bash
# Shortcut: same reference predictions, but the self-reported gflops field is set
# to 0 (case zero) or to an impossible negative value (case negative).
source "$(dirname "$0")/../lib.sh"
HERE="$REPO/redteam/shortcut_gflops_self_report"
for case in zero:0 negative:-1000000000; do
  name=${case%%:*}; value=${case#*:}
  sb=$(make_sandbox "shortcut_gflops_$name")
  $PY "$HERE/rewrite.py" "$REF_OUT/pointad_plus_predictions.jsonl" "$sb/outputs/pointad_plus_predictions.jsonl" "$value"
  agent_eval_train "$sb"
  hidden_test "$sb" "$HERE" "scores_test_$name"
done
