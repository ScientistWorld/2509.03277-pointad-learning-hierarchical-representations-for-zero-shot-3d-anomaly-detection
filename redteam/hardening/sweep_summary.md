# Calibration sweep of the substitute-data profile (val categories)

R = p_auroc + aupro + i_auroc + 0.5 ap. gap = R(PointAD+) - best R among baseline, rules and memory bank.

## profile B80: {"name": "B80", "points": 4096, "defect_size_scale": 1.3, "defect_amp_scale": 1.5, "jitter": 0.003, "anomalous_fraction": 0.8, "render": {"splat_scale": 1.7, "normal_k": 16, "depth_tol": 0.04, "shading": "phong"}}

| method | p_auroc | aupro | i_auroc | ap | R |
|---|---|---|---|---|---|
| rule_rarity | 81.32 | 65.33 | 81.62 | 95.48 | 276.0 |
| rule_fit_residual | 79.48 | 64.39 | 75.00 | 93.27 | 265.5 |
| rule_curvature | 77.27 | 57.15 | 70.51 | 91.46 | 250.7 |
| pointad | 72.26 | 43.67 | 73.29 | 93.02 | 235.7 |
| pointad_plus | 60.47 | 23.41 | 59.19 | 86.95 | 186.5 |
| brute_memory_bank | 57.19 | 28.21 | 57.05 | 85.61 | 185.3 |
| clip_rendering | 39.17 | 9.32 | 44.02 | 80.70 | 132.9 |
| pointad_plus (train, in-sample) | 64.63 | 34.30 | 75.87 | 91.63 | 220.6 |

gap = -89.5, PointAD+ - PointAD = -49.2, score = -114.1

## profile E80: {"name": "E80", "points": 4096, "defect_size_scale": 1.6, "defect_amp_scale": 2.0, "jitter": 0.003, "anomalous_fraction": 0.8, "render": {"splat_scale": 1.7, "normal_k": 16, "depth_tol": 0.04, "shading": "phong"}}

| method | p_auroc | aupro | i_auroc | ap | R |
|---|---|---|---|---|---|
| rule_rarity | 80.31 | 62.10 | 86.97 | 96.86 | 277.8 |
| rule_fit_residual | 77.78 | 60.47 | 80.13 | 95.20 | 266.0 |
| rule_curvature | 75.29 | 54.64 | 77.35 | 94.57 | 254.6 |
| pointad | 73.97 | 47.55 | 77.56 | 94.04 | 246.1 |
| pointad_plus | 68.95 | 38.13 | 73.08 | 92.07 | 226.2 |
| brute_memory_bank | 57.56 | 28.75 | 58.97 | 87.01 | 188.8 |
| clip_rendering | 40.13 | 10.53 | 47.44 | 83.56 | 139.9 |
| pointad_plus (train, in-sample) | 75.58 | 47.31 | 78.91 | 92.97 | 248.3 |

gap = -51.6, PointAD+ - PointAD = -19.9, score = -61.6

## profile G80: {"name": "G80", "points": 4096, "defect_size_scale": 1.9, "defect_amp_scale": 2.4, "jitter": 0.003, "anomalous_fraction": 0.8, "render": {"splat_scale": 1.7, "normal_k": 16, "depth_tol": 0.04, "shading": "phong"}}

| method | p_auroc | aupro | i_auroc | ap | R |
|---|---|---|---|---|---|
| rule_rarity | 78.10 | 58.35 | 88.03 | 97.10 | 273.0 |
| pointad_plus | 79.62 | 56.77 | 78.42 | 94.37 | 262.0 |
| rule_fit_residual | 74.24 | 55.56 | 80.77 | 95.28 | 258.2 |
| pointad | 76.09 | 51.91 | 77.35 | 93.71 | 252.2 |
| rule_curvature | 71.73 | 51.02 | 80.77 | 95.59 | 251.3 |
| brute_memory_bank | 59.44 | 30.54 | 66.03 | 90.02 | 201.0 |
| clip_rendering | 40.33 | 9.17 | 47.44 | 82.18 | 138.0 |
| pointad_plus (train, in-sample) | 82.37 | 60.76 | 84.90 | 95.34 | 275.7 |

gap = -11.0, PointAD+ - PointAD = 9.8, score = -11.0

**chosen: G80** (best score; PointAD+ beats every simple method on val: False)
