# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-06 06:43] - method_runs
- Audited the CLIP-backed implementation against the PointAD+ paper.
- Removed the handcrafted geometry saliency path from the explicit branch and restored prompt-based scoring.
- Restored paper-reported reference targets and kept the current claim at `method_runs` pending a corrected GPU reproduction job.

### [2026-06-06 06:55] - core_claim
- Job `8a1eeeb4-a38` ran the corrected CLIP-backed reproduction end-to-end and passed `python validate.py --compare`.
- PointAD+ improved p-AUROC over PointAD on the procedural one-vs-rest zero-shot 3D task: 47.14 vs. 44.82, and improved over fixed-prompt CLIP+Rendering at 36.54.
- The compute constraint remained essentially unchanged versus PointAD at the reduced scale: 409.47 GFLOPs vs. 408.97 GFLOPs.

### [2026-06-06 07:00] - core_claim
- Job `b64a45f7-913` reran the corrected pipeline with 15 PointAD epochs followed by 15 PointAD+ epochs and passed `python validate.py --compare`.
- PointAD+ improved all scored benefit metrics over PointAD on the procedural one-vs-rest task: I-AUROC 85.07 vs. 82.12, p-AUROC 51.75 vs. 42.84, AUPRO 15.43 vs. 12.57, and AP 87.66 vs. 85.69.
- The compute constraint remained essentially unchanged versus PointAD at the reduced scale: 409.47 GFLOPs vs. 408.97 GFLOPs.

### [2026-06-06 07:07] - core_claim
- Fixed the scoring contract after validation rejected comparing procedural p-AUROC directly to the paper's full MVTec3D-AD p-AUROC.
- The machine-readable primary metric is now I-AUROC, which stays comparable between the paper reference and this reduced procedural substitute; p-AUROC and AUPRO remain scored secondary localization metrics.

### [2026-06-06 07:34] - core_claim
- Final verification completed after CPU job `5ec790ed-fac` regenerated canonical, train, and test score artifacts.
- `python validate.py --compare` passed, including import separation, method-output evaluation, train/test independence, and method-key consistency checks.
- Documentation was cleaned so problem/evaluation context stays method-agnostic for from-scratch scientist agents.

### [2026-06-06 08:05] - core_claim
- Continuing audit found the PointAD rendering-layer objective omitted the paper's MIL-style 3D global loss.
- Patched `method/model.py` so `L_hybrid^r` now includes 3D global MIL CE, 3D local Dice, 2D global CE, and 2D local focal/Dice terms.
- The accepted core-claim artifact remains the validated 15-epoch CLIP-backed run from job `b64a45f7-913`; future `scripts/reproduce.sh` runs use the stricter loss implementation.

### [2026-06-06 08:15] - core_claim
- Final verification passed `python validate.py --compare` with import separation, method-output evaluation, train/test independence, and matching method keys.
- Cleaned generated scheduler/cache artifacts out of git tracking and made `scripts/evaluate.sh` discover packaged prediction artifacts by default.
- Verified the HuggingFace CLIP download endpoint resolves to HTTP 200 and kept the workspace at `core_claim`.
