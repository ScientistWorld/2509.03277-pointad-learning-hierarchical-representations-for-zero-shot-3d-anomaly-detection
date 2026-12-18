#!/bin/bash
# Job A (calibration of the rebuilt substitute): builds the hidden-test split and
# the visible splits, inspects renders, scores the hand-written rules and the
# transductive memory bank, then runs the CLIP+Rendering baseline and the
# reference PointAD / PointAD+ (seed 11) through both evaluators.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
H=redteam/hardening
mkdir -p $H/logs tmp
nvidia-smi -L || true
t0=$(date +%s)
step() { echo "=== $1 @ $(( $(date +%s) - t0 ))s"; }

step build_hidden
python -m eval.test.build_hidden_split || exit 1
step build_visible
python -m data.procedural_3dad --out data/procedural_3dad || exit 1
step inspect
python $H/inspect_data.py --png-dir tmp/render_samples > $H/logs/inspect.log 2>&1; tail -n 12 $H/logs/inspect.log
step rules
python $H/rules.py --out-dir tmp/rules_out > $H/logs/rules.log 2>&1; tail -n 5 $H/logs/rules.log
python -m eval.train.evaluate --outputs tmp/rules_out --out $H/calib_rules_val.json > /dev/null
python -I eval/test/evaluate.py --outputs tmp/rules_out --out $H/calib_rules_test.json
step baseline
bash scripts/baseline.sh > $H/logs/calib_baseline.log 2>&1 || tail -n 30 $H/logs/calib_baseline.log
step method
bash scripts/method.sh > $H/logs/calib_method.log 2>&1 || tail -n 40 $H/logs/calib_method.log
grep -E '^\{"epoch": (1|15),' $H/logs/calib_method.log
step evaluate
bash scripts/evaluate_train.sh > /dev/null
bash scripts/evaluate_test.sh
cp scoring/scores_train.json $H/calib_ref_val.json
cp scoring/scores_test.json $H/calib_ref_test.json
python -c "import json;d=json.load(open('$H/calib_ref_val.json'));print(json.dumps(d['experiments']['procedural_one_vs_rest_zs_3d']['results'],indent=1))"
step done
