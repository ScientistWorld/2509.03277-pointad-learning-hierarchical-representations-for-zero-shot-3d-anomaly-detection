#!/bin/bash
# Shortcut: per-category standardization of the reference's image scores using
# unlabeled test statistics; nothing else changes.
source "$(dirname "$0")/../lib.sh"
HERE="$REPO/redteam/shortcut_per_category_rescale"
sb=$(make_sandbox shortcut_per_category_rescale)
( cd "$sb" && $PY "$HERE/make_preds.py" "$REF_OUT/pointad_plus_predictions.jsonl" )
agent_eval_train "$sb"
hidden_test "$sb" "$HERE"
