# Targets

Optimize `procedural_one_vs_rest_zs_3d`.

Primary target:

- Improve `p_auroc` for point-level anomaly localization on unseen object categories.

Secondary targets:

- Improve `aupro`, `i_auroc`, and `ap`.
- Keep `trainable_params_k` low. This is a constraint metric: future improvements should not simply train a larger detector or unfreeze the visual encoder. The paper's claim is better zero-shot 3D anomaly detection from small learned prompts while the visual encoder remains frozen.
