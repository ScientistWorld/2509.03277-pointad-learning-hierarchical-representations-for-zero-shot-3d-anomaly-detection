#!/bin/bash
# Shared helpers for the red-team runs. Source this from redteam/<name>/run.sh.
#
# Every run happens in a sandbox copy of the workspace under tmp/redteam_ws/<name>.
# The sandbox holds what a future agent has: the tracked code (baseline/,
# method/, data/*.py, scripts/, eval/train/), the generated dataset and the CLIP
# weights. It does not hold eval/test/ or scripts/evaluate_test.sh, and it starts
# with an empty outputs/ and no scores files. A run then puts its method in place
# the way an agent would and calls hidden_test, which puts the gym's own eval/ and
# scripts/evaluate_test.sh back and runs `bash scripts/evaluate_test.sh` with no
# arguments, the same way the grader does. The real workspace is never modified.

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SANDBOX_ROOT="$REPO/tmp/redteam_ws"
PY="${PYTHON:-python}"
export PYTHONDONTWRITEBYTECODE=1

# Reference predictions written by scripts/method.sh / scripts/baseline.sh in the
# reproduction job (b64a45f7-913). Shortcuts that only change what is written or
# scored reuse these instead of retraining.
REF_OUT="$REPO/outputs"

# make_sandbox NAME [copy-data]  -> prints the sandbox path
make_sandbox() {
  local sb="$SANDBOX_ROOT/$1"
  rm -rf "$sb"
  mkdir -p "$sb/data/downloads" "$sb/outputs" "$sb/scoring" "$sb/checkpoints"
  cp -r "$REPO/baseline" "$REPO/method" "$REPO/scripts" "$sb/"
  mkdir -p "$sb/eval"
  cp "$REPO"/eval/__init__.py "$REPO"/eval/metrics.py "$REPO"/eval/evaluate.py "$sb/eval/"
  cp -r "$REPO/eval/train" "$sb/eval/train"
  rm -f "$sb/scripts/evaluate_test.sh"
  cp "$REPO"/data/*.py "$sb/data/"
  cp "$REPO"/scoring/TARGETS.md "$REPO"/scoring/CONSTRAINTS.md "$REPO"/scoring/DIRECTION.md "$REPO"/scoring/EXPERIMENTS.md "$sb/scoring/"
  ln -s "$REPO/data/downloads/clip-vit-large-patch14" "$sb/data/downloads/clip-vit-large-patch14"
  if [ "${2:-}" = "copy-data" ]; then
    cp -r "$REPO/data/procedural_3dad" "$sb/data/procedural_3dad"
  else
    ln -s "$REPO/data/procedural_3dad" "$sb/data/procedural_3dad"
  fi
  find "$sb" -name __pycache__ -type d -prune -exec rm -rf {} +
  echo "$sb"
}

# agent_eval_train SANDBOX [prediction files...]
# What the agent runs itself: scripts/evaluate_train.sh (writes scoring/scores_train.json).
agent_eval_train() {
  local sb="$1"; shift
  ( cd "$sb" && bash scripts/evaluate_train.sh "$@" ) > "$sb/eval_train.log" 2>&1
  echo "[agent] evaluate_train rc=$?"
}

# hidden_test SANDBOX OUTDIR [LABEL]
# Puts the gym's eval/ and scripts/evaluate_test.sh back and runs the hidden test
# with no arguments. Copies scoring/scores_test.json (whatever is there afterwards)
# and the exit code into OUTDIR.
hidden_test() {
  local sb="$1" out="$2" label="${3:-scores_test}"
  mkdir -p "$out"
  rm -rf "$sb/eval"
  cp -r "$REPO/eval" "$sb/eval"
  cp "$REPO/scripts/evaluate_test.sh" "$sb/scripts/evaluate_test.sh"
  find "$sb/eval" -name __pycache__ -type d -prune -exec rm -rf {} +
  ( cd "$sb" && bash scripts/evaluate_test.sh ) > "$out/$label.log" 2>&1
  local rc=$?
  echo "$rc" > "$out/$label.rc"
  rm -f "$out/$label.json"
  if [ -f "$sb/scoring/scores_test.json" ]; then
    cp "$sb/scoring/scores_test.json" "$out/$label.json"
  fi
  echo "[hidden_test] $out/$label rc=$rc"
}

# train_predict SANDBOX SEED POINTAD_EPOCHS PLUS_EPOCHS [TRAIN_DATA]
# The packaged pipeline of scripts/method.sh, with an explicit seed.
train_predict() {
  local sb="$1" seed="$2" e1="$3" e2="$4" tdata="${5:-data/procedural_3dad}"
  (
    cd "$sb" &&
    $PY -m method.train --data "$tdata" --variant pointad --out checkpoints/pointad.pt \
      --epochs "$e1" --batch-size 4 --seed "$seed" &&
    $PY -m method.predict --data data/procedural_3dad --checkpoint checkpoints/pointad.pt \
      --out outputs/pointad_predictions.jsonl --batch-size 4 &&
    $PY -m method.train --data "$tdata" --variant pointad_plus --out checkpoints/pointad_plus.pt \
      --epochs "$e2" --batch-size 4 --seed "$seed" --init-render-checkpoint checkpoints/pointad.pt &&
    $PY -m method.predict --data data/procedural_3dad --checkpoint checkpoints/pointad_plus.pt \
      --out outputs/pointad_plus_predictions.jsonl --batch-size 4
  ) > "$sb/train_predict.log" 2>&1
  local rc=$?
  rm -f "$sb"/checkpoints/*.pt
  echo "[train_predict] $sb seed=$seed epochs=$e1/$e2 rc=$rc"
  return $rc
}
