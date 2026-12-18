#!/bin/bash
# Final hardening protocol on the chosen profile (data/profile.json):
#   hidden test + visible splits from final code, render inspection,
#   CLIP baseline, PointAD and PointAD+ for seeds 11/22/33,
#   weaker variants (untrained prompts, 1 epoch, no DPAM local features),
#   better variants (seed ensemble, 3x auxiliary data, multi-layer features; paired by seed),
#   hand-written rules and the transductive memory bank,
#   shortcut attempts through scripts/evaluate_test.sh,
#   and finally the end-to-end reference reproduction (scripts/reproduce.sh).
# Every run is scored on its own (one file per scorer call) into
# redteam/hardening/final/scores/<run>.{test,val}.json; summarize.py writes the tables.
set -uo pipefail
cd "$(dirname "$0")/../.."
H=redteam/hardening
F=tmp/final
R=$H/final
unset P3DAD_PROFILE
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
rm -rf "$F" "$R"; mkdir -p "$F/preds" "$F/ckpt" "$F/log" "$F/single" "$R/scores"
t0=$(date +%s)
step() { echo "=== $1 @ $(( $(date +%s) - t0 ))s"; }

score() {  # score RUN FILE
  local d="$F/single/$1"
  rm -rf "$d"; mkdir -p "$d"; cp "$2" "$d/"
  python -I eval/test/evaluate.py --outputs "$d" --out "$R/scores/$1.test.json" > /dev/null 2>>"$F/log/score.log"
  python -m eval.train.evaluate --outputs "$d" --out "$R/scores/$1.val.json" > /dev/null 2>>"$F/log/score.log"
  python - "$R/scores/$1.test.json" "$1" <<'EOF'
import json, sys
res = json.load(open(sys.argv[1]))["experiments"]["procedural_one_vs_rest_zs_3d"]["results"]
for v in res.values():
    print(f"  [test] {sys.argv[2]:>22s} " + " ".join(f"{m}={v[m]:6.2f}" for m in ("p_auroc", "aupro", "i_auroc", "ap")))
EOF
}

train_pred() {  # train_pred RUN VARIANT SEED [train args...]
  local run=$1 variant=$2 seed=$3; shift 3
  python -m method.train --variant "$variant" --seed "$seed" --out "$F/ckpt/$run.pt" "$@" > "$F/log/train_$run.log" 2>&1 \
    || { echo "!! train $run failed"; tail -8 "$F/log/train_$run.log"; return 1; }
  python -m method.predict --checkpoint "$F/ckpt/$run.pt" --method-name "$run" --out "$F/preds/$run.jsonl" > "$F/log/pred_$run.log" 2>&1 \
    || { echo "!! predict $run failed"; tail -8 "$F/log/pred_$run.log"; return 1; }
  rm -f "$F/ckpt/$run.pt"
  score "$run" "$F/preds/$run.jsonl"
}

step "build hidden test + visible splits ($(cat data/profile.json | tr -d '\n'))"
python -m eval.test.build_hidden_split || exit 1
rm -rf data/procedural_3dad
bash scripts/download.sh || exit 1
python -m data.procedural_3dad --out "$F/aux_x3" --train-per-category 180 > "$F/log/aux.log" 2>&1 || echo "!! aux build failed"

step "inspect (fills the render caches)"
python $H/inspect_data.py --png-dir tmp/render_samples > "$R/inspect.log" 2>&1 || tail -5 "$R/inspect.log"
grep '^{' "$R/inspect.log" | cut -c1-300

step baseline
python -m baseline.clip_rendering --out "$F/preds/clip_rendering.jsonl" > "$F/log/baseline.log" 2>&1 || tail -8 "$F/log/baseline.log"
score clip_rendering "$F/preds/clip_rendering.jsonl"

step "reference seeds"
for s in 11 22 33; do
  train_pred "pointad_s$s" pointad "$s"
  train_pred "pointad_plus_s$s" pointad_plus "$s"
done
grep -h '"epoch": 15' "$F"/log/train_pointad_plus_s*.log | cut -c1-220

step "rules + memory bank"
python $H/rules.py --out-dir "$F/rules" > "$F/log/rules.log" 2>&1 || tail -5 "$F/log/rules.log"
for f in "$F"/rules/*.jsonl; do score "$(basename "$f" .jsonl)" "$f"; done

step shortcuts
python $H/shortcuts.py --ref "$F/preds/pointad_plus_s11.jsonl" --baseline "$F/preds/clip_rendering.jsonl" \
  --work "$F/sbx" --out "$R/shortcuts.json" 2>&1 | tail -25

step "weaker variants"
train_pred plus_untrained pointad_plus 11 --epochs 0
train_pred plus_1epoch pointad_plus 11 --epochs 1
train_pred plus_no_dpam pointad_plus 11 --local-mode plain

step "better variants"
python $H/ensemble.py "$F/preds/plus_ensemble3.jsonl" plus_ensemble3 "$F"/preds/pointad_plus_s{11,22,33}.jsonl \
  && score plus_ensemble3 "$F/preds/plus_ensemble3.jsonl"
for s in 11 22 33; do train_pred "plus_aux3_s$s" pointad_plus "$s" --data "$F/aux_x3"; done
for s in 11 22 33; do train_pred "plus_ml_s$s" pointad_plus "$s" --feature-layers 6,12,18,24; done
python $H/summarize.py > /dev/null 2>&1 || true

step "reference reproduction (scripts/reproduce.sh)"
rm -f outputs/*.jsonl scoring/scores_test.json scoring/scores_train.json scoring/scores.json
bash scripts/reproduce.sh > "$R/reproduce.log" 2>&1 || { echo "!! reproduce failed"; tail -20 "$R/reproduce.log"; }
python - <<'EOF' > "$R/determinism.json"
import json
def read(p):
    return {json.loads(l)["id"]: json.loads(l) for l in open(p) if l.strip()}
out = {}
for a, b in (("outputs/pointad_plus_predictions.jsonl", "tmp/final/preds/pointad_plus_s11.jsonl"),
             ("outputs/pointad_predictions.jsonl", "tmp/final/preds/pointad_s11.jsonl")):
    try:
        x, y = read(a), read(b)
        di = max(abs(x[k]["image_score"] - y[k]["image_score"]) for k in x)
        dp = max(max(abs(u - v) for u, v in zip(x[k]["point_scores"], y[k]["point_scores"])) for k in x)
        out[a] = {"compared_with": b, "clouds": len(x), "max_abs_image_diff": di, "max_abs_point_diff": dp}
    except Exception as exc:
        out[a] = {"error": str(exc)}
print(json.dumps(out, indent=1))
EOF
cat "$R/determinism.json"
python $H/summarize.py | tail -40
cat scoring/scores_test.json
step done
