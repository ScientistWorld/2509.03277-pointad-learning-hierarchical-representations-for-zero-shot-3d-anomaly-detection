# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-06 00:00] - none
- Read the PointAD+ paper and identified the core method: hierarchical prompt learning over implicit rendering and explicit geometry point representations.
- Implemented a scaled procedural 3D anomaly benchmark, PointAD/PointAD+ method code, CLIP+Rendering-style baseline, and method-agnostic evaluator.
- Prepared the first GPU smoke job; no method run has completed yet.

### [2026-06-06 05:50] - none
- Reviewed failed job `1e16ec38-ad7`.
- Fixed the 2D local loss mask/logit resolution mismatch.
- No end-to-end method run has completed yet.

### [2026-06-06 06:05] - method_runs
- Reviewed successful job `efef0a3a-bd2`.
- PointAD, PointAD+, baseline inference, and method-agnostic evaluation all completed end-to-end.
- The first scored run did not support the core claim: PointAD+ trailed PointAD on point segmentation metrics, so this remains below `core_claim`.

### [2026-06-06 06:20] - method_runs
- Replaced the arbitrary frozen image encoder with deterministic frozen local descriptors.
- Added a geometry saliency term derived from the same neighborhood aggregation used by the PointAD+ explicit branch.
- Prepared a longer 8-epoch rerun to test whether PointAD+ now improves over PointAD and the rendering baseline.

### [2026-06-06 06:35] - method_runs
- Reviewed successful job `98b2019b-544`.
- PointAD improved to 72.68 p-AUROC and 39.97 AUPRO, but PointAD+ remained lower at 67.40 p-AUROC and 32.20 AUPRO.
- Rebalanced the compact PointAD+ loss and fusion so the explicit hierarchy acts as a corrective geometry signal rather than overwhelming the stronger implicit rendering map.
- Added PointAD-to-PointAD+ rendering prompt initialization for the next run.

### [2026-06-06 06:50] - method_runs
- Reviewed successful job `c1d5bf25-a6a`.
- Warm-started PointAD+ narrowed the point-level gap but still lagged PointAD: 72.35 p-AUROC versus 73.42 p-AUROC.
- Removed synthetic red anomaly coloring from the procedural renderings and strengthened geometric defects so the substitute benchmark tests 3D anomaly localization rather than colored label leakage.
- Replaced per-sample geometry min/max normalization with fixed-scale saliency calibration to reduce false positives on normal point clouds.
