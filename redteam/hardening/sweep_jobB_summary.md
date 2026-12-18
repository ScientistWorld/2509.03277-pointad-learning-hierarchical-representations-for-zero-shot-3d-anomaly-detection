# Sweep in job B (592f23d1-9c2): profiles A and B scored; E, C, D hit CUDA OOM (another process on the shared GPU). PointAD+ point scores here were rounded to 7 decimals (precision bug, fixed afterwards).

R = p_auroc + aupro + i_auroc + 0.5 ap. gap = R(PointAD+) - best R among baseline, rules and memory bank.

## profile A: {"name": "A", "points": 4096, "defect_size_scale": 1.0, "defect_amp_scale": 1.0, "jitter": 0.003, "render": {"splat_scale": 1.7, "normal_k": 16, "depth_tol": 0.04, "shading": "phong"}}

| method | p_auroc | aupro | i_auroc | ap | R |
|---|---|---|---|---|---|
| rule_fit_residual | 86.18 | 67.81 | 78.26 | 84.07 | 274.3 |
| rule_rarity | 81.08 | 61.61 | 75.00 | 80.11 | 257.7 |
| rule_curvature | 79.82 | 56.16 | 71.09 | 77.86 | 246.0 |
| brute_memory_bank | 53.93 | 19.34 | 53.78 | 58.22 | 156.2 |
| pointad | 53.60 | 15.94 | 55.08 | 57.86 | 153.5 |
| clip_rendering | 39.91 | 9.69 | 52.73 | 59.15 | 131.9 |
| pointad_plus | 36.22 | 8.39 | 56.12 | 58.43 | 129.9 |
| pointad_plus (train, in-sample) | 41.86 | 10.25 | 76.17 | 77.11 | 166.8 |

gap = -144.3, PointAD+ - PointAD = -23.6, score = -156.1

## profile B: {"name": "B", "points": 4096, "defect_size_scale": 1.3, "defect_amp_scale": 1.5, "jitter": 0.003, "render": {"splat_scale": 1.7, "normal_k": 16, "depth_tol": 0.04, "shading": "phong"}}

| method | p_auroc | aupro | i_auroc | ap | R |
|---|---|---|---|---|---|
| rule_fit_residual | 78.94 | 60.48 | 83.72 | 88.38 | 267.3 |
| rule_rarity | 77.98 | 60.46 | 81.25 | 84.52 | 262.0 |
| rule_curvature | 75.29 | 54.09 | 71.61 | 78.81 | 240.4 |
| pointad | 67.89 | 39.42 | 65.89 | 71.21 | 208.8 |
| brute_memory_bank | 58.10 | 25.84 | 59.64 | 61.59 | 174.4 |
| pointad_plus | 46.10 | 11.23 | 62.76 | 66.82 | 153.5 |
| clip_rendering | 40.72 | 8.56 | 51.56 | 56.38 | 129.0 |
| pointad_plus (train, in-sample) | 52.75 | 15.59 | 73.56 | 73.61 | 178.7 |

gap = -113.8, PointAD+ - PointAD = -55.3, score = -141.5

## profile E: {"name": "E", "points": 4096, "defect_size_scale": 1.6, "defect_amp_scale": 2.0, "jitter": 0.003, "render": {"splat_scale": 1.7, "normal_k": 16, "depth_tol": 0.04, "shading": "phong"}}

| method | p_auroc | aupro | i_auroc | ap | R |
|---|---|---|---|---|---|
| rule_rarity | 75.92 | 58.07 | 83.59 | 86.32 | 260.7 |
| rule_fit_residual | 74.15 | 55.80 | 85.29 | 90.45 | 260.5 |
| rule_curvature | 72.25 | 51.61 | 74.74 | 79.24 | 238.2 |
| brute_memory_bank | 61.56 | 29.18 | 69.40 | 70.27 | 195.3 |
| no_predictions (train, in-sample) | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 |

PointAD+ missing: profile skipped.

## profile C: {"name": "C", "points": 8192, "defect_size_scale": 1.0, "defect_amp_scale": 1.0, "jitter": 0.003, "render": {"splat_scale": 1.7, "normal_k": 16, "depth_tol": 0.04, "shading": "phong"}}

| method | p_auroc | aupro | i_auroc | ap | R |
|---|---|---|---|---|---|
| rule_rarity | 83.19 | 67.72 | 74.87 | 80.20 | 265.9 |
| rule_curvature | 82.32 | 63.94 | 70.31 | 76.03 | 254.6 |
| rule_fit_residual | 82.43 | 66.92 | 66.15 | 72.88 | 251.9 |
| brute_memory_bank | 56.04 | 21.63 | 58.20 | 58.57 | 165.2 |
| no_predictions (train, in-sample) | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 |

PointAD+ missing: profile skipped.

## profile D: {"name": "D", "points": 8192, "defect_size_scale": 1.3, "defect_amp_scale": 1.5, "jitter": 0.003, "render": {"splat_scale": 1.7, "normal_k": 16, "depth_tol": 0.04, "shading": "phong"}}

| method | p_auroc | aupro | i_auroc | ap | R |
|---|---|---|---|---|---|
| rule_rarity | 80.97 | 65.29 | 77.60 | 80.98 | 264.4 |
| rule_curvature | 80.48 | 62.06 | 73.83 | 79.73 | 256.2 |
| rule_fit_residual | 79.04 | 62.02 | 73.44 | 79.82 | 254.4 |
| brute_memory_bank | 57.52 | 25.57 | 63.28 | 61.43 | 177.1 |
| no_predictions (train, in-sample) | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 |

PointAD+ missing: profile skipped.

**chosen: NONE (no profile where PointAD+ beats every simple method on val)**
