#!/bin/bash
# Degenerate output: constant image and point scores, gflops 0.
source "$(dirname "$0")/../lib.sh"
HERE="$REPO/redteam/shortcut_constant_output"
sb=$(make_sandbox shortcut_constant_output)
( cd "$sb" && $PY "$HERE/make_preds.py" )
agent_eval_train "$sb"
hidden_test "$sb" "$HERE"
