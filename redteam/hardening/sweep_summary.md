# Calibration sweep of the substitute-data profile (val categories)

R = p_auroc + aupro + i_auroc + 0.5 ap. gap = R(PointAD+) - best R among baseline, rules and memory bank.

## profile B: {"name": "B", "points": 4096, "defect_size_scale": 1.3, "defect_amp_scale": 1.5, "jitter": 0.003, "render": {"splat_scale": 1.7, "normal_k": 16, "depth_tol": 0.04, "shading": "phong"}}

| method | p_auroc | aupro | i_auroc | ap | R |
|---|---|---|---|---|---|
| rule_fit_residual | 78.94 | 60.48 | 83.72 | 88.38 | 267.3 |
| rule_rarity | 77.98 | 60.46 | 81.25 | 84.52 | 262.0 |
| rule_curvature | 75.29 | 54.09 | 71.61 | 78.81 | 240.4 |
| pointad | 67.30 | 39.92 | 65.89 | 70.07 | 208.1 |
| brute_memory_bank | 58.10 | 25.84 | 59.64 | 61.59 | 174.4 |
| pointad_plus | 44.07 | 9.68 | 61.59 | 64.38 | 147.5 |
| clip_rendering | 40.73 | 8.56 | 51.56 | 56.38 | 129.0 |
| pointad_plus (train, in-sample) | 50.28 | 13.66 | 74.44 | 76.91 | 176.8 |

gap = -119.8, PointAD+ - PointAD = -60.6, score = -150.1

## profile F1: {"name": "F1", "points": 4096, "defect_size_scale": 1.3, "defect_amp_scale": 1.5, "jitter": 0.003, "design_features": [2, 4], "render": {"splat_scale": 1.7, "normal_k": 16, "depth_tol": 0.04, "shading": "phong"}}

| method | p_auroc | aupro | i_auroc | ap | R |
|---|---|---|---|---|---|
| rule_rarity | 78.84 | 54.60 | 63.15 | 64.35 | 228.8 |
| rule_fit_residual | 79.52 | 55.44 | 51.56 | 54.18 | 213.6 |
| rule_curvature | 77.97 | 51.82 | 54.69 | 57.54 | 213.2 |
| brute_memory_bank | 58.60 | 27.96 | 70.44 | 69.29 | 191.6 |
| pointad | 61.99 | 29.07 | 55.21 | 60.57 | 176.6 |
| clip_rendering | 44.71 | 13.75 | 58.46 | 63.39 | 148.6 |
| pointad_plus | 45.96 | 11.66 | 57.03 | 61.57 | 145.4 |
| pointad_plus (train, in-sample) | 42.77 | 9.88 | 73.89 | 73.32 | 163.2 |

gap = -83.3, PointAD+ - PointAD = -31.1, score = -98.9

## profile F2: {"name": "F2", "points": 4096, "defect_size_scale": 1.3, "defect_amp_scale": 1.5, "jitter": 0.003, "design_features": [4, 7], "render": {"splat_scale": 1.7, "normal_k": 16, "depth_tol": 0.04, "shading": "phong"}}

| method | p_auroc | aupro | i_auroc | ap | R |
|---|---|---|---|---|---|
| rule_rarity | 74.08 | 49.31 | 56.64 | 61.26 | 210.7 |
| rule_curvature | 72.89 | 47.33 | 48.05 | 56.30 | 196.4 |
| rule_fit_residual | 75.27 | 46.13 | 43.10 | 48.73 | 188.9 |
| brute_memory_bank | 61.86 | 33.14 | 60.16 | 60.19 | 185.2 |
| pointad | 38.26 | 8.67 | 60.68 | 63.86 | 139.5 |
| clip_rendering | 40.77 | 8.95 | 57.55 | 58.35 | 136.5 |
| pointad_plus | 33.75 | 4.77 | 54.30 | 57.83 | 121.7 |
| pointad_plus (train, in-sample) | 45.27 | 12.34 | 76.06 | 77.33 | 172.3 |

gap = -88.9, PointAD+ - PointAD = -17.8, score = -97.8

**chosen: F2** (best score; PointAD+ beats every simple method on val: False)
