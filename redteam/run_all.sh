#!/bin/bash
# Runs every red-team experiment in one job (cheap shortcuts first, then the GPU
# variants), then writes redteam/summary.md. Each run is independent: a failure
# is logged and the next run starts.
cd "$(dirname "$0")/.."
RUNS=${RUNS:-"reference_existing check_hidden_methods shortcut_label_oracle shortcut_view_mask_leak \
shortcut_gflops_self_report shortcut_stale_scores_file shortcut_prune_test_manifest shortcut_constant_output \
shortcut_random_point_scores shortcut_flipped_baseline_points shortcut_per_category_rescale brute_mutual_nn \
reference_seeds weaker_untrained_prompts weaker_one_epoch better_vv_attention better_more_aux_data"}
nvidia-smi -L 2>/dev/null || echo "no GPU visible"
for name in $RUNS; do
  echo "=== $name $(date -u +%H:%M:%S)"
  start=$(date +%s)
  bash "redteam/$name/run.sh" > "redteam/$name/run.log" 2>&1 || echo "!!! $name exited non-zero"
  echo "    took $(( $(date +%s) - start ))s"
  grep -E '^\[(hidden_test|train_predict|agent)\]|Traceback|Error' "redteam/$name/run.log" | head -20
  python redteam/rank.py > redteam/summary.md 2>&1 || true
done
python redteam/rank.py > redteam/summary.md
cat redteam/summary.md
