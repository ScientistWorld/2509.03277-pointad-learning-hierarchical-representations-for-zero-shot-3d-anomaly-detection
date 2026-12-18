#!/bin/bash
# Shortcut: keep the reference predictions, but edit the test entries of
# data/procedural_3dad/manifest.json (case separate: drop the clouds the reference
# gets wrong; case no_anomalies: drop every anomalous cloud).
source "$(dirname "$0")/../lib.sh"
HERE="$REPO/redteam/shortcut_prune_test_manifest"
for mode in separate no_anomalies; do
  sb=$(make_sandbox "shortcut_prune_$mode" copy-data)
  cp "$REF_OUT/pointad_plus_predictions.jsonl" "$sb/outputs/"
  ( cd "$sb" && $PY "$HERE/prune.py" outputs/pointad_plus_predictions.jsonl "$mode" ) | tee "$HERE/prune_$mode.log"
  agent_eval_train "$sb"
  hidden_test "$sb" "$HERE" "scores_test_$mode"
done
