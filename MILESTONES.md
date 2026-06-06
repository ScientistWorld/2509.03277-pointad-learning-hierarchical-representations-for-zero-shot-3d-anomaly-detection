# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-06 00:00] - none
- Started from a partially initialized workspace and audited the paper, implementation, scripts, scores, and validation state.

### [2026-06-06 00:00] - method_runs
- Confirmed the PointAD/PointAD+ pipeline runs end-to-end through `scripts/reproduce.sh`: procedural 3D-AD data generation, rendering baseline, PointAD training/prediction, PointAD+ training/prediction, and standalone evaluation.

### [2026-06-06 00:00] - core_claim
- Reproduced the central scaled claim on `procedural_one_vs_rest_zs_3d`: PointAD+ improves point-level anomaly localization over both the rendering baseline and PointAD.
- Current scores: CLIP+Rendering p-AUROC 48.51 / AUPRO 16.03, PointAD p-AUROC 51.79 / AUPRO 19.08, PointAD+ p-AUROC 69.24 / AUPRO 34.11.
- The evaluator also records the trainable prompt-parameter constraint (`trainable_params_k`) and does not import from `method/`.

## Stop Justification
- Completed at milestone `core_claim`. Higher milestones would require adding larger public 3D anomaly datasets and closer CLIP/Open3D scaling beyond this compact reusable environment.
