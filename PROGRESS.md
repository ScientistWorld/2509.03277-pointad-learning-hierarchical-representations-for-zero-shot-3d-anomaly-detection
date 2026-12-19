# Progress

## Current state (Iteration 11, hardening)

- **Data.** Procedural substitute for MVTec3D-AD (`data/procedural_3dad.py`, settings in `data/profile.json`):
  - 4096-point clouds from parametric object families, with random pose, jitter and quantisation, and 80% anomalous instances;
  - two auxiliary train categories, three val categories, and four hidden-test categories built by `eval/test/build_hidden_split.py` (answers only in `eval/test/hidden_labels.json`).
- **Rendering.** `data/render.py`: 9 views at the paper's X-axis angles, 336 px, hole-free lit splats, point-pixel correspondence and z-buffer visibility.
- **Method.** `method/`: PointAD and PointAD+ with frozen CLIP ViT-L/14@336 and DPAM local features. Implements implicit point scores (Eqs. 9-10), the hybrid rendering loss (Eqs. 6, 11-14), explicit G-aggregated point features (Eqs. 3-5), the geometry Dice loss (Eq. 17), cross-hierarchy alignment (Eq. 18) and the paper's inference rule. Training is deterministic.
- **Baseline.** `baseline/clip_rendering.py`: untrained CLIP+Rendering.
- **Scoring.** Self-contained `eval/test` (hidden test) and `eval/train` (val) scorers: per-category p_auroc / aupro / i_auroc / ap; invalid files score 0.

## Results (hidden test, `scoring/scores_test.json`)

| method | p_auroc | aupro | i_auroc | ap |
|---|---:|---:|---:|---:|
| CLIP+Rendering | 36.20 | 7.90 | 49.48 | 82.25 |
| PointAD | 79.07 | 54.23 | 80.43 | 93.37 |
| PointAD+ | 81.83 | 58.64 | 81.38 | 93.45 |

Seeds 11/22/33 and the variant, shortcut and baseline runs are in `HARDENING.md` and `redteam/hardening/final/summary.md`.

## Open issues

See `HARDENING.md` §6. The main ones:
- on the val slice a hand-written rarity rule outranks the reference;
- the PointAD+ > PointAD gap is only marginally above seed noise;
- defects are larger than in MVTec3D-AD;
- MVTec3D-AD itself is not obtainable here.
