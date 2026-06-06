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
