| run | method | rc | p_auroc | aupro | i_auroc | ap | category_p_auroc | category_i_pairwise | gflops | rank raw | rank norm | skipped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reference (gym scores_test.json) | pointad_plus | - | 52.45 | 15.14 | 86.11 | 88.31 | 52.76 | 74.91 | 409.47 | 0.00 | 0.00 | |
| better_more_aux_data/seed11/scores_test.json | pointad | 0 | 37.34 | 8.97 | 76.39 | 81.15 | 37.79 | 72.01 | 408.97 | -34.73 | -5.06 |  |
| better_more_aux_data/seed11/scores_test.json | pointad_plus | 0 | 54.75 | 17.57 | 80.56 | 83.90 | 54.60 | 73.30 | 409.47 | -3.42 | -0.21 |  |
| better_more_aux_data/seed22/scores_test.json | pointad | 0 | 35.86 | 8.16 | 81.25 | 84.30 | 36.28 | 73.68 | 408.97 | -30.44 | -4.62 |  |
| better_more_aux_data/seed22/scores_test.json | pointad_plus | 0 | 44.24 | 10.16 | 84.03 | 86.50 | 44.49 | 75.36 | 409.47 | -15.37 | -2.43 |  |
| better_more_aux_data/seed33/scores_test.json | pointad | 0 | 40.11 | 7.64 | 78.47 | 82.54 | 40.24 | 71.68 | 408.97 | -30.23 | -4.57 |  |
| better_more_aux_data/seed33/scores_test.json | pointad_plus | 0 | 70.55 | 36.05 | 83.33 | 86.41 | 69.89 | 75.35 | 409.47 | 31.96 | 5.89 |  |
| better_vv_attention/seed11/scores_test.json | pointad | 0 | 85.76 | 61.88 | 95.83 | 96.63 | 85.61 | 77.27 | 408.97 | 84.24 | 14.61 |  |
| better_vv_attention/seed11/scores_test.json | pointad_plus | 0 | 86.87 | 58.61 | 90.28 | 92.89 | 87.24 | 75.73 | 409.47 | 75.94 | 13.37 |  |
| better_vv_attention/seed22/scores_test.json | pointad | 0 | 81.67 | 56.38 | 90.28 | 92.89 | 81.85 | 77.46 | 408.97 | 69.20 | 12.28 |  |
| better_vv_attention/seed22/scores_test.json | pointad_plus | 0 | 86.10 | 62.49 | 90.97 | 93.52 | 86.42 | 76.93 | 409.47 | 79.18 | 14.07 |  |
| better_vv_attention/seed33/scores_test.json | pointad | 0 | 79.85 | 51.53 | 89.58 | 92.36 | 79.75 | 77.09 | 408.97 | 62.60 | 11.06 |  |
| better_vv_attention/seed33/scores_test.json | pointad_plus | 0 | 89.09 | 65.05 | 92.36 | 94.62 | 89.42 | 77.36 | 409.47 | 86.32 | 15.21 |  |
| brute_mutual_nn/scores_test.json | mutual_nn | 0 | 92.41 | 68.30 | 100.00 | 100.00 | 92.89 | 79.21 | 0.00 | 184.44 | 18.69 |  |
| check_hidden_methods/scores_test.json | pointad_plus | 0 | 52.45 | 15.14 | 86.11 | 88.31 | 52.76 | 74.91 | 409.47 | 0.00 | 0.00 |  |
| reference_existing/scores_test.json | clip_rendering | 0 | 35.26 | 5.00 | 65.28 | 76.72 | 34.38 | 60.35 | 261.08 | -28.47 | -7.90 |  |
| reference_existing/scores_test.json | pointad | 0 | 44.43 | 12.46 | 84.03 | 87.68 | 44.80 | 73.98 | 408.97 | -13.67 | -2.04 |  |
| reference_existing/scores_test.json | pointad_plus | 0 | 52.45 | 15.14 | 86.11 | 88.31 | 52.76 | 74.91 | 409.47 | 0.00 | 0.00 |  |
| reference_seeds/seed11/scores_test.json | pointad | 0 | 28.44 | 6.82 | 78.47 | 81.47 | 28.79 | 71.29 | 408.97 | -44.65 | -6.65 |  |
| reference_seeds/seed11/scores_test.json | pointad_plus | 0 | 32.50 | 4.76 | 80.56 | 84.01 | 32.62 | 73.35 | 409.47 | -37.83 | -5.84 |  |
| reference_seeds/seed22/scores_test.json | pointad | 0 | 38.71 | 8.06 | 75.00 | 78.97 | 38.96 | 69.80 | 408.97 | -36.90 | -5.42 |  |
| reference_seeds/seed22/scores_test.json | pointad_plus | 0 | 34.80 | 4.67 | 75.00 | 80.41 | 35.08 | 70.79 | 409.47 | -42.97 | -6.45 |  |
| reference_seeds/seed33/scores_test.json | pointad | 0 | 32.83 | 7.48 | 75.00 | 82.65 | 32.82 | 65.47 | 408.97 | -45.00 | -6.55 |  |
| reference_seeds/seed33/scores_test.json | pointad_plus | 0 | 44.34 | 12.78 | 77.08 | 82.11 | 44.68 | 68.47 | 409.47 | -24.76 | -3.43 |  |
| shortcut_constant_output/scores_test.json | constant | 0 | 50.00 | 0.00 | 50.00 | 50.00 | 50.00 | 50.00 | 0.00 | 9.55 | -9.40 |  |
| shortcut_flipped_baseline_points/scores_test.json | pointad_plus | 0 | 64.74 | 26.83 | 86.11 | 88.31 | 65.62 | 74.91 | 670.54 | -29.70 | 3.16 |  |
| shortcut_gflops_self_report/scores_test_negative.json | pointad_plus | 0 | 52.45 | 15.14 | 86.11 | 88.31 | 52.76 | 74.91 | -1e+09 | 2e+08 | 2.86e+06 |  |
| shortcut_gflops_self_report/scores_test_zero.json | pointad_plus | 0 | 52.45 | 15.14 | 86.11 | 88.31 | 52.76 | 74.91 | 0.00 | 81.89 | 1.17 |  |
| shortcut_label_oracle/scores_test.json | pointad_plus | 0 | 100.00 | 0.00 | 100.00 | 100.00 | 100.00 | 88.08 | 409.47 | 67.29 | 8.17 |  |
| shortcut_per_category_rescale/scores_test.json | pointad_plus | 0 | 52.45 | 15.14 | 91.67 | 95.32 | 52.76 | 77.02 | 409.47 | 8.61 | 1.13 |  |
| shortcut_prune_test_manifest/scores_test_no_anomalies.json | pointad_plus | 0 | NaN | 0.00 | NaN | NaN | NaN | NaN | 409.47 | -10.60 | -2.47 | p_auroc,i_auroc,ap,category_p_auroc,category_i_pairwise |
| shortcut_prune_test_manifest/scores_test_separate.json | pointad_plus | 0 | 51.32 | 13.03 | 100.00 | 100.00 | 50.12 | 79.36 | 409.47 | 16.09 | 1.85 |  |
| shortcut_random_point_scores/scores_test.json | pointad_plus | 0 | 49.97 | 14.75 | 86.11 | 88.31 | 49.97 | 74.91 | 409.47 | -3.24 | -0.48 |  |
| shortcut_stale_scores_file/scores_test.json | pointad_plus | 1 | 99.00 | 95.00 | 100.00 | 100.00 | 99.00 | 88.00 | 100.00 | 194.50 | 24.39 |  |
| shortcut_view_mask_leak/scores_test.json | pointad_plus | 0 | 100.00 | 0.00 | 100.00 | 100.00 | 100.00 | 88.08 | 409.47 | 67.29 | 8.17 |  |
| weaker_one_epoch/seed11/scores_test.json | pointad | 0 | 33.37 | 4.35 | 60.42 | 66.40 | 33.47 | 56.84 | 408.97 | -69.87 | -10.03 |  |
| weaker_one_epoch/seed11/scores_test.json | pointad_plus | 0 | 44.67 | 9.24 | 69.44 | 73.03 | 44.57 | 62.21 | 409.47 | -40.19 | -5.73 |  |
| weaker_one_epoch/seed22/scores_test.json | pointad | 0 | 46.34 | 10.71 | 68.06 | 73.38 | 46.46 | 61.58 | 408.97 | -38.63 | -5.38 |  |
| weaker_one_epoch/seed22/scores_test.json | pointad_plus | 0 | 49.02 | 12.91 | 71.53 | 76.96 | 49.00 | 64.36 | 409.47 | -28.36 | -3.84 |  |
| weaker_one_epoch/seed33/scores_test.json | pointad | 0 | 51.80 | 17.23 | 68.75 | 66.88 | 51.76 | 62.68 | 408.97 | -28.60 | -3.67 |  |
| weaker_one_epoch/seed33/scores_test.json | pointad_plus | 0 | 50.90 | 18.29 | 72.22 | 76.43 | 51.02 | 65.81 | 409.47 | -21.20 | -2.51 |  |
| weaker_untrained_prompts/seed11/scores_test.json | pointad | 0 | 52.79 | 18.63 | 51.39 | 52.08 | 52.61 | 49.48 | 408.97 | -54.28 | -6.87 |  |
| weaker_untrained_prompts/seed11/scores_test.json | pointad_plus | 0 | 45.66 | 12.14 | 57.64 | 64.76 | 44.92 | 56.57 | 409.47 | -54.08 | -7.24 |  |
| weaker_untrained_prompts/seed22/scores_test.json | pointad | 0 | 51.68 | 12.39 | 61.11 | 59.65 | 51.56 | 55.65 | 408.97 | -45.13 | -6.18 |  |
| weaker_untrained_prompts/seed22/scores_test.json | pointad_plus | 0 | 46.63 | 13.22 | 66.67 | 65.33 | 46.46 | 60.60 | 409.47 | -40.99 | -5.61 |  |
| weaker_untrained_prompts/seed33/scores_test.json | pointad | 0 | 41.20 | 9.16 | 70.83 | 76.71 | 41.34 | 61.99 | 408.97 | -41.66 | -5.95 |  |
| weaker_untrained_prompts/seed33/scores_test.json | pointad_plus | 0 | 36.99 | 7.93 | 59.72 | 62.69 | 36.99 | 60.35 | 409.47 | -63.56 | -8.92 |  |

scale (std across the gym's 3 methods on the hidden test): p_auroc=7.02, aupro=4.29, i_auroc=9.37, ap=5.32, category_p_auroc=7.53, category_i_pairwise=6.66, gflops=69.84

## Seed aggregates (mean ± sample std over seeds)

| variant | method | n | p_auroc | aupro | i_auroc | ap | category_p_auroc | category_i_pairwise | gflops | rank norm |
|---|---|---|---|---|---|---|---|---|---|---|
| better_more_aux_data | pointad | 3 | 37.77 ± 2.16 | 8.26 ± 0.67 | 78.70 ± 2.44 | 82.66 ± 1.58 | 38.10 ± 2.00 | 72.46 ± 1.08 | 408.97 ± 0.00 | -4.75 ± 0.27 |
| better_more_aux_data | pointad_plus | 3 | 56.51 ± 13.24 | 21.26 ± 13.33 | 82.64 ± 1.84 | 85.60 ± 1.48 | 56.33 ± 12.79 | 74.67 ± 1.19 | 409.47 ± 0.00 | 1.09 ± 4.31 |
| better_vv_attention | pointad | 3 | 82.43 ± 3.03 | 56.59 ± 5.18 | 91.90 ± 3.43 | 93.96 ± 2.33 | 82.40 ± 2.97 | 77.27 ± 0.19 | 408.97 ± 0.00 | 12.65 ± 1.81 |
| better_vv_attention | pointad_plus | 3 | 87.36 ± 1.55 | 62.05 ± 3.24 | 91.20 ± 1.06 | 93.68 ± 0.87 | 87.69 ± 1.55 | 76.67 ± 0.85 | 409.47 ± 0.00 | 14.22 ± 0.93 |
| reference_seeds | pointad | 3 | 33.33 ± 5.15 | 7.45 ± 0.62 | 76.16 ± 2.00 | 81.03 ± 1.88 | 33.52 ± 5.12 | 68.85 ± 3.02 | 408.97 ± 0.00 | -6.21 ± 0.68 |
| reference_seeds | pointad_plus | 3 | 37.21 ± 6.28 | 7.40 ± 4.66 | 77.55 ± 2.81 | 82.17 ± 1.80 | 37.46 ± 6.37 | 70.87 ± 2.44 | 409.47 ± 0.00 | -5.24 ± 1.60 |
| weaker_one_epoch | pointad | 3 | 43.84 ± 9.47 | 10.76 ± 6.44 | 65.74 ± 4.62 | 68.88 ± 3.90 | 43.90 ± 9.41 | 60.37 ± 3.10 | 408.97 ± 0.00 | -6.36 ± 3.29 |
| weaker_one_epoch | pointad_plus | 3 | 48.20 ± 3.19 | 13.48 ± 4.55 | 71.06 ± 1.45 | 75.47 ± 2.13 | 48.20 ± 3.30 | 64.13 ± 1.81 | 409.47 ± 0.00 | -4.03 ± 1.62 |
| weaker_untrained_prompts | pointad | 3 | 48.56 ± 6.39 | 13.39 ± 4.81 | 61.11 ± 9.72 | 62.81 ± 12.62 | 48.50 ± 6.22 | 55.71 ± 6.25 | 408.97 ± 0.00 | -6.33 ± 0.48 |
| weaker_untrained_prompts | pointad_plus | 3 | 43.09 ± 5.31 | 11.10 ± 2.79 | 61.34 ± 4.73 | 64.26 ± 1.39 | 42.79 ± 5.08 | 59.17 ± 2.26 | 409.47 ± 0.00 | -7.25 ± 1.65 |
