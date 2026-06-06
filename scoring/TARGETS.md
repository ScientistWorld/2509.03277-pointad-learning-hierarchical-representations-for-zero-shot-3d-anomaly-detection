# Targets

Optimize `procedural_one_vs_rest_zs_3d`.

Primary target:

- Improve `i_auroc` for object-level anomaly detection on unseen object categories. This is the machine-readable primary metric because it remains numerically comparable between the paper's MVTec3D-AD reference and the reduced procedural substitute.

Secondary targets:

- Improve `p_auroc`, `aupro`, and `ap` for point-level localization, regional localization, and image-level precision.
- Improve `category_p_auroc` and `category_i_pairwise` so gains hold across both held-out procedural categories rather than only one unseen object type.
- Keep `gflops` low. This is the constraint metric: future improvements should not gain accuracy only by using more rendered views, higher-resolution inputs, or a much larger frozen encoder without reporting the added computation.
