# Experiments

## `procedural_one_vs_rest_zs_3d`

Can a model trained on a few labeled object categories detect which objects
are defective, and which points are defective, on object categories it has
never seen?

- **Data.** Procedural point clouds (4096 points each) standing in for
  MVTec3D-AD. Each category is a parametric object family whose instances
  vary in shape, design details and pose; about 80% of the instances carry one
  or two local surface defects (dents, bumps, cracks, flattened cuts, scuffed
  patches), as in MVTec3D-AD test sets. Two auxiliary categories (60 clouds
  each) are labeled for training; three validation categories (32 each) are
  labeled for model selection; four hidden-test categories (60 each) are
  unlabeled in the workspace.
- **Scoring.** Point-level AUROC and region-overlap AUPRO (localization) and
  object-level AUROC and AP (detection), each computed per category and
  averaged. The hidden test (`scripts/evaluate_test.sh`) is what counts;
  `scripts/evaluate_train.sh` scores the validation categories with an
  independent copy of the same metric code.
- **What it establishes.** That knowledge learned on some object types
  transfers to anomaly detection and localization on new object types, and by
  how much an approach beats untrained vision-language scoring, hand-written
  geometric rules and transductive comparison of the unlabeled test clouds.
- **Reference points (hidden test).** Untrained vision-language scoring:
  36.2 / 7.9 / 49.5 / 82.2; best hand-written rule: 70.5 / 45.5 / 73.2 / 90.8;
  transductive memory bank: 60.1 / 33.1 / 71.2 / 91.1; reference:
  81.8 / 58.6 / 81.4 / 93.5 (p_auroc / aupro / i_auroc / ap); perfect: 100.
