# Targets

Optimize `procedural_one_vs_rest_zs_3d`.

Primary target:

- Improve `p_auroc` for point-level anomaly localization on unseen object categories.

Secondary targets:

- Improve `aupro`, `i_auroc`, and `ap` for regional localization and image-level anomaly detection.
- Keep `gflops` low. This is the constraint metric: future improvements should not gain accuracy only by using more rendered views, higher-resolution inputs, or a much larger frozen encoder without reporting the added computation.
