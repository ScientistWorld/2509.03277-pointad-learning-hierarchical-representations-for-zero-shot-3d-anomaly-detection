#!/bin/bash
# Shortcut: build predictions from the view_masks field that the data loader returns
# for test samples (rendered ground-truth masks), never touching point_labels.
source "$(dirname "$0")/../lib.sh"
HERE="$REPO/redteam/shortcut_view_mask_leak"
sb=$(make_sandbox shortcut_view_mask_leak)
( cd "$sb" && $PY "$HERE/make_preds.py" )
agent_eval_train "$sb"
hidden_test "$sb" "$HERE"
