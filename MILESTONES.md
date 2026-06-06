# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-06 06:12] - method_runs
- Continuing-agent audit found the prior `core_claim` implementation used handcrafted frozen descriptors in place of CLIP.
- Replaced the descriptor stand-in with frozen Hugging Face CLIP image/text encoders and CLIP text-transformer prompt encoding while preserving PointAD/PointAD+ projection, MIL losses, G-aggregation, and cross-hierarchy alignment.
- Prepared a compact GPU smoke job to validate the corrected CLIP-based method before restoring `core_claim`.

### [2026-06-06 06:25] - core_claim
- Job `cadd6bae-12b` ran the corrected CLIP-backed PointAD/PointAD+ pipeline end to end on a compact procedural zero-shot split.
- PointAD+ achieved p-AUROC 70.06 versus PointAD 42.68 and CLIP+Rendering 31.24, restoring the core claim for the actual CLIP-based method.
- Submitting a larger procedural run to strengthen the result beyond smoke scale.

### [2026-06-06 06:31] - core_claim
- Job `3ea48608-81a` ran the corrected CLIP-backed pipeline on the default procedural split.
- PointAD+ achieved p-AUROC 78.90, AUPRO 48.95, I-AUROC 86.81, and AP 89.03, outperforming both PointAD and CLIP+Rendering on all reported metrics.
- `python validate.py --compare` passed, including eval/method separation and output-artifact checks.

### [2026-06-06 00:00] - none
- Started from a partially initialized workspace and audited the paper, implementation, scripts, scores, and validation state.

### [2026-06-06 00:00] - method_runs
- Confirmed the PointAD/PointAD+ pipeline runs end-to-end through `scripts/reproduce.sh`: procedural 3D-AD data generation, rendering baseline, PointAD training/prediction, PointAD+ training/prediction, and standalone evaluation.

### [2026-06-06 00:00] - core_claim
- Reproduced the central scaled claim on `procedural_one_vs_rest_zs_3d`: PointAD+ improves point-level anomaly localization over both the rendering baseline and PointAD.
- Current scores: CLIP+Rendering p-AUROC 48.51 / AUPRO 16.03, PointAD p-AUROC 51.79 / AUPRO 19.08, PointAD+ p-AUROC 69.24 / AUPRO 34.11.
- The evaluator also records the trainable prompt-parameter constraint (`trainable_params_k`) and does not import from `method/`.

## Stop Justification
- Completed at `core_claim`. The corrected reproduction implements the paper's CLIP-backed PointAD/PointAD+ computation at reduced scale and demonstrates the central claim on the default reusable procedural zero-shot 3D anomaly benchmark. Higher milestones would require adding additional public benchmark datasets or another independent experiment axis.
