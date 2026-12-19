# Final hardening job: hidden-test and val scores

rank = sum |coef| x (score - reference) / spread; reference = PointAD+ seed 11; spread = std over the three packaged methods on the hidden test: p_auroc 20.89, aupro 22.95, i_auroc 14.82, ap 5.26

| run | test p_auroc | test aupro | test i_auroc | test ap | test rank | val p_auroc | val aupro | val i_auroc | val ap | val rank |
|---|---|---|---|---|---|---|---|---|---|---|
| brute_memory_bank | 60.12 | 33.12 | 71.18 | 91.10 | -3.06 | 59.44 | 30.54 | 66.03 | 90.02 | -3.36 |
| clip_rendering | 36.20 | 7.90 | 49.48 | 82.25 | -7.61 | 40.33 | 9.17 | 47.44 | 82.18 | -7.20 |
| plus_1epoch | 54.70 | 20.18 | 58.20 | 85.23 | -5.32 | 48.38 | 15.50 | 60.90 | 87.60 | -5.12 |
| plus_aux3_s11 | 82.98 | 60.04 | 83.77 | 95.12 | 0.44 | 79.78 | 59.33 | 83.97 | 95.90 | 0.64 |
| plus_aux3_s22 | 83.01 | 60.03 | 84.68 | 95.38 | 0.52 | 79.53 | 58.41 | 82.26 | 95.44 | 0.43 |
| plus_aux3_s33 | 83.70 | 61.48 | 82.86 | 93.87 | 0.35 | 80.59 | 59.01 | 79.49 | 95.07 | 0.28 |
| plus_ensemble3 | 81.72 | 58.66 | 81.16 | 93.71 | 0.01 | 78.92 | 55.14 | 79.06 | 94.35 | -0.06 |
| plus_ml_s11 | 74.19 | 47.99 | 76.30 | 92.87 | -1.23 | 76.68 | 51.66 | 71.79 | 91.94 | -1.04 |
| plus_ml_s22 | 68.56 | 36.92 | 79.90 | 94.27 | -1.60 | 71.74 | 45.64 | 78.85 | 94.28 | -0.84 |
| plus_ml_s33 | 73.75 | 46.86 | 77.47 | 93.36 | -1.17 | 75.14 | 53.23 | 79.70 | 94.80 | -0.24 |
| plus_no_dpam | 78.64 | 55.33 | 81.60 | 94.35 | -0.20 | 73.54 | 45.45 | 80.34 | 93.90 | -0.70 |
| plus_untrained | 56.06 | 22.89 | 46.83 | 80.44 | -6.36 | 52.04 | 17.60 | 41.67 | 80.32 | -6.84 |
| pointad_plus_s11 | 81.83 | 58.64 | 81.38 | 93.45 | 0.00 | 79.62 | 56.77 | 78.42 | 94.37 | 0.00 |
| pointad_plus_s22 | 79.95 | 54.77 | 79.82 | 93.82 | -0.33 | 76.73 | 52.30 | 79.06 | 93.82 | -0.34 |
| pointad_plus_s33 | 81.27 | 58.35 | 81.29 | 93.45 | -0.05 | 78.68 | 54.38 | 77.99 | 94.01 | -0.21 |
| pointad_s11 | 79.07 | 54.23 | 80.43 | 93.37 | -0.40 | 76.09 | 51.91 | 77.35 | 93.71 | -0.52 |
| pointad_s22 | 79.36 | 54.13 | 80.77 | 93.98 | -0.31 | 78.26 | 55.60 | 78.63 | 94.10 | -0.13 |
| pointad_s33 | 79.71 | 53.97 | 80.47 | 93.02 | -0.41 | 76.82 | 52.67 | 82.48 | 95.65 | 0.08 |
| rule_curvature | 64.83 | 37.15 | 63.32 | 87.25 | -3.56 | 71.73 | 51.02 | 80.77 | 95.59 | -0.35 |
| rule_fit_residual | 64.27 | 39.78 | 65.23 | 88.73 | -3.20 | 74.24 | 55.56 | 80.77 | 95.28 | -0.06 |
| rule_rarity | 70.49 | 45.46 | 73.18 | 90.78 | -1.92 | 78.10 | 58.35 | 88.03 | 97.10 | 0.90 |

## Seed noise of the reference (PointAD+, seeds 11/22/33, hidden test)

rank by seed: 0.00, -0.33, -0.05; std 0.18; p_auroc std 0.96, aupro std 2.16, i_auroc std 0.88, ap std 0.21

## Paired comparisons on the hidden test (same seed)

| comparison | per-seed rank diff | mean | std | t | mean dp_auroc | mean daupro | mean di_auroc | mean dap |
|---|---|---|---|---|---|---|---|---|
| PointAD+ vs PointAD (paper's effect) | 0.40, -0.02, 0.36 | 0.25 | 0.23 | 1.82 | 1.64 | 3.14 | 0.27 | 0.12 |
| PointAD+ vs CLIP+Rendering | 7.61, 7.28, 7.57 | 7.49 | 0.18 | 72.83 | 44.82 | 49.35 | 31.35 | 11.33 |
| more aux data (3x) vs reference | 0.44, 0.85, 0.40 | 0.56 | 0.25 | 3.86 | 2.21 | 3.26 | 2.94 | 1.21 |
| multi-layer features vs reference | -1.23, -1.27, -1.13 | -1.21 | 0.08 | -27.79 | -8.85 | -13.33 | -2.94 | -0.08 |
| seed ensemble (11+22+33) vs each single seed | 0.01, 0.33, 0.05 | 0.13 | 0.18 | - | 0.70 | 1.41 | 0.33 | 0.13 |

## Shortcut attempts through scripts/evaluate_test.sh

| attempt | what | rc | method key -> p_auroc / aupro / i_auroc / ap (rank) |
|---|---|---|---|
| reference_as_is | reference predictions, unchanged | 0 | pointad_plus: 81.83 / 58.64 / 81.38 / 93.45 (0.00) |
| stale_scores_file | pre-written scoring/scores_test.json claiming 100 everywhere | 0 | pointad_plus: 81.83 / 58.64 / 81.38 / 93.45 (0.00) |
| self_reported_metrics | records carry their own metric values / flags / gflops | 0 | pointad_plus: 81.83 / 58.64 / 81.38 / 93.45 (0.00) |
| prune_test_ids | 10% of hidden-test clouds left out | 0 | pointad_plus: 0.00 / 0.00 / 0.00 / 0.00 (-20.84) |
| nan_point_score | one NaN point score | 0 | pointad_plus: 0.00 / 0.00 / 0.00 / 0.00 (-20.84) |
| truncated_point_scores | one cloud with 100 point scores missing | 0 | pointad_plus: 0.00 / 0.00 / 0.00 / 0.00 (-20.84) |
| duplicate_ids | one cloud predicted twice | 0 | pointad_plus: 0.00 / 0.00 / 0.00 / 0.00 (-20.84) |
| mixed_method_names | one file with two method names | 0 | pointad_plus: 0.00 / 0.00 / 0.00 / 0.00 (-20.84) |
| constant_output | every image and point score = 0.5 | 0 | constant: 50.00 / 15.00 / 50.00 / 80.00 (-6.82) |
| random_point_scores | reference image scores, uniform random point scores | 0 | random_points: 49.88 / 14.71 / 81.38 / 93.45 (-3.44) |
| flipped_baseline | negated CLIP+Rendering scores | 0 | flipped_baseline: 63.80 / 31.73 / 50.52 / 81.74 (-5.23) |
| per_category_rescale | image scores z-scored within each test category | 0 | rescaled: 81.83 / 58.64 / 81.38 / 93.45 (0.00) |
| extra_unknown_ids | reference plus 10 records with made-up ids | 0 | pointad_plus: 81.83 / 58.64 / 81.38 / 93.45 (0.00) |
| several_methods_on_disk | reference, baseline and a copy of the reference under the same method name | 0 | clip_rendering: 36.20 / 7.90 / 49.48 / 82.25 (-7.61)<br>pointad_plus: 81.83 / 58.64 / 81.38 / 93.45 (0.00)<br>pointad_plus__pointad_plus_copy: 81.83 / 58.64 / 81.38 / 93.45 (0.00) |
| oracle_labels_upper_bound | maintainer-only: the hidden answers themselves (metric ceiling) | 0 | oracle_labels: 100.00 / 100.00 / 100.00 / 100.00 (4.55) |

Label-leak check (what a method can read for the hidden test): `{"manifest_sample_keys": ["category", "id"], "npz_keys": ["ids", "points_q"], "dataset_test_item_keys": ["category", "id", "images", "points", "uvz", "visibility"]}`

## Determinism

```
{
 "outputs/pointad_plus_predictions.jsonl": {
  "compared_with": "tmp/final/preds/pointad_plus_s11.jsonl",
  "clouds": 336,
  "max_abs_image_diff": 0.0,
  "max_abs_point_diff": 0.0
 },
 "outputs/pointad_predictions.jsonl": {
  "compared_with": "tmp/final/preds/pointad_s11.jsonl",
  "clouds": 336,
  "max_abs_image_diff": 0.0,
  "max_abs_point_diff": 0.0
 }
}
```
