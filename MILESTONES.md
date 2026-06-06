# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-06 06:43] - method_runs
- Audited the CLIP-backed implementation against the PointAD+ paper.
- Removed the handcrafted geometry saliency path from the explicit branch and restored prompt-based scoring.
- Restored paper-reported reference targets and kept the current claim at `method_runs` pending a corrected GPU reproduction job.

### [2026-06-06 06:55] - core_claim
- Job `8a1eeeb4-a38` ran the corrected CLIP-backed reproduction end-to-end and passed `python validate.py --compare`.
- PointAD+ improved the primary p-AUROC metric over PointAD on the procedural one-vs-rest zero-shot 3D task: 47.14 vs. 44.82, and improved over fixed-prompt CLIP+Rendering at 36.54.
- The compute constraint remained essentially unchanged versus PointAD at the reduced scale: 409.47 GFLOPs vs. 408.97 GFLOPs.
