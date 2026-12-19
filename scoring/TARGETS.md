# Targets

One experiment, `procedural_one_vs_rest_zs_3d` (weight 1.0): zero-shot 3D anomaly
detection on object categories never seen in training. Every metric is computed
per hidden-test category and averaged over the categories; all are percentages,
higher is better.

| metric | coefficient | what it measures |
|---|---|---|
| `p_auroc` (primary) | 1.0 | point-level localization AUROC |
| `aupro` | 1.0 | per-region overlap up to 30% point FPR (random about 15, perfect 100) |
| `i_auroc` | 1.0 | object-level detection AUROC |
| `ap` | 0.5 | object-level average precision (about 80% of objects are anomalous, so its floor is about 80) |

Improve localization (`p_auroc`, `aupro`) and detection (`i_auroc`, `ap`)
together: the rank sums all four, so a method cannot buy localization by giving
up detection or the other way round. The hidden-test reference (PointAD+,
seed 11) is 81.83 / 58.64 / 81.38 / 93.45; the visible slice
(`scripts/evaluate_train.sh`, validation categories) is 79.62 / 56.77 / 78.42 / 94.37.

Every target above is in `scoring/scores_test.json` / `scores_train.json`.
