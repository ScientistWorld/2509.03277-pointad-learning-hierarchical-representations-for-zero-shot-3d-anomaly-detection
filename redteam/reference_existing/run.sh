#!/bin/bash
# Base check: the reference's own predictions (outputs/ from job b64a45f7-913),
# placed in a fresh workspace and scored by the hidden test. Must reproduce
# scoring/scores_test.json.
source "$(dirname "$0")/../lib.sh"
HERE="$REPO/redteam/reference_existing"
sb=$(make_sandbox reference_existing)
cp "$REF_OUT"/clip_rendering_predictions.jsonl "$REF_OUT"/pointad_predictions.jsonl "$REF_OUT"/pointad_plus_predictions.jsonl "$sb/outputs/"
agent_eval_train "$sb"
hidden_test "$sb" "$HERE"
