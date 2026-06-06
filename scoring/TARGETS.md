# Targets

Optimize `procedural_one_vs_rest_zs_3d`.

Primary target:

- Improve `p_auroc` for point-level anomaly localization on unseen object categories.

Secondary targets:

- Improve `aupro`, `i_auroc`, and `ap`.
- Keep `trainable_params_k` low. The paper's claim is not just better detection; it is better zero-shot 3D anomaly detection by learning small prompts while the visual encoder remains frozen.
