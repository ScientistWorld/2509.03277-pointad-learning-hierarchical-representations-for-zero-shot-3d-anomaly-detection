#!/bin/bash
# Calibration sweep of the substitute-data profile, on the visible splits only
# (the hidden test is built after the choice). For every profile in
# redteam/hardening/profiles/: build train/val, render, run the CLIP baseline,
# train PointAD and PointAD+ (seed 11, paper settings), score val, score the
# hand-written rules and the memory bank on val, and score PointAD+ on its own
# training clouds (fit diagnostic). Then select_profile.py picks the profile.
set -uo pipefail
cd "$(dirname "$0")/../.."
H=redteam/hardening
PROFILES=${PROFILES:-"B80 E80 G80"}
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
t0=$(date +%s)
for P in $PROFILES; do
  W=tmp/sweep/$P
  rm -rf "$W"; mkdir -p "$W/out" "$W/insample" "$W/ckpt" "$W/log"
  export P3DAD_PROFILE=$H/profiles/$P.json
  echo "=== profile $P @ $(( $(date +%s) - t0 ))s: $(cat $P3DAD_PROFILE | tr -d '\n')"
  python -m data.procedural_3dad --out "$W/data" > "$W/log/build.log" 2>&1 || { echo "build failed"; tail -5 "$W/log/build.log"; continue; }
  python $H/inspect_data.py --data "$W/data" --splits train val --png-dir "$W/png" --per-category 3 > "$W/log/inspect.log" 2>&1 || tail -5 "$W/log/inspect.log"
  grep '^{' "$W/log/inspect.log" | cut -c1-260
  echo "  rendered @ $(( $(date +%s) - t0 ))s"
  python -m baseline.clip_rendering --data "$W/data" --splits val --out "$W/out/clip_rendering.jsonl" > "$W/log/baseline.log" 2>&1 || tail -5 "$W/log/baseline.log"
  for V in pointad pointad_plus; do
    python -m method.train --data "$W/data" --variant $V --out "$W/ckpt/$V.pt" --seed 11 > "$W/log/train_$V.log" 2>&1 || tail -8 "$W/log/train_$V.log"
    grep -E '^\{"epoch": (1|15),' "$W/log/train_$V.log" | cut -c1-200
    python -m method.predict --data "$W/data" --checkpoint "$W/ckpt/$V.pt" --splits val --out "$W/out/$V.jsonl" > "$W/log/pred_$V.log" 2>&1 || tail -5 "$W/log/pred_$V.log"
  done
  python -m method.predict --data "$W/data" --checkpoint "$W/ckpt/pointad_plus.pt" --splits train --out "$W/insample/pointad_plus.jsonl" > "$W/log/pred_insample.log" 2>&1 || tail -5 "$W/log/pred_insample.log"
  echo "  trained @ $(( $(date +%s) - t0 ))s"
  python $H/rules.py --data "$W/data" --no-test --out-dir "$W/out" > "$W/log/rules.log" 2>&1 || tail -5 "$W/log/rules.log"
  python -m eval.train.evaluate --data "$W/data" --outputs "$W/out" --out "$W/val.json" > /dev/null 2>"$W/log/eval.log" || tail -5 "$W/log/eval.log"
  python -m eval.train.evaluate --data "$W/data" --outputs "$W/insample" --out "$W/train_insample.json" --split train > /dev/null 2>>"$W/log/eval.log"
  python - "$W/val.json" "$W/train_insample.json" <<'EOF'
import json, sys
for path in sys.argv[1:]:
    try:
        res = json.load(open(path))["experiments"]["procedural_one_vs_rest_zs_3d"]["results"]
    except Exception as exc:
        print("  ", path, "missing", exc); continue
    for k, v in res.items():
        print(f"  {path.split('/')[-1]:>20s} {k:>20s} " + " ".join(f"{m}={v[m]:6.2f}" for m in ("p_auroc", "aupro", "i_auroc", "ap")))
EOF
  rm -f "$W"/ckpt/*.pt
  unset P3DAD_PROFILE
done
echo "=== select @ $(( $(date +%s) - t0 ))s"
python $H/select_profile.py tmp/sweep $PROFILES > tmp/sweep/chosen.txt
cat $H/sweep_summary.md | tail -3
echo "chosen: $(cat tmp/sweep/chosen.txt)"
