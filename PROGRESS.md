# Progress

## What Works

- Paper analysis is complete enough for the core claim.
- A scaled procedural 3D-AD dataset generator is implemented in `data/`, including multi-view images, masks, point-pixel correspondence, and per-point visibility.
- `method/` implements PointAD and PointAD+ with frozen CLIP image/text encoders, learnable hierarchical prompts encoded by CLIP's text transformer, implicit point projection, G-aggregation, geometry prompt alignment, and cross-hierarchy alignment.
- `baseline/` implements a fixed-prompt CLIP+Rendering baseline without importing the method implementation.
- `eval/` scores prediction artifacts without importing `method/`.

## Results Achieved

Previous procedural jobs showed that a CLIP-backed PointAD+ path could outperform PointAD, but the continuing audit found two integrity issues in those scores: the explicit branch mixed in a handcrafted geometry saliency detector, and `reference.json` contained reproduced procedural values instead of paper-reported values. Those prior numbers are no longer used.

Job `8a1eeeb4-a38` ran the corrected code end-to-end for 8 PointAD epochs followed by 8 PointAD+ epochs. The job completed successfully in about 3 minutes and passed `python validate.py --compare`.

Current corrected scores on `procedural_one_vs_rest_zs_3d`:

| Method | p-AUROC | AUPRO | I-AUROC | AP | GFLOPs |
|---|---:|---:|---:|---:|---:|
| Fixed-prompt CLIP+Rendering | 36.54 | 5.26 | 62.67 | 70.78 | 261.08 |
| PointAD | 44.82 | 12.46 | 79.17 | 84.37 | 408.97 |
| PointAD+ | 47.14 | 11.74 | 80.38 | 84.07 | 409.47 |

This supports `core_claim` at the reduced procedural scale: the actual PointAD+ computation improves the primary point-level localization metric over both the fixed-prompt baseline and PointAD, while adding only 0.49 scaled GFLOPs over PointAD. It also slightly improves I-AUROC over PointAD. AUPRO and AP are slightly lower than PointAD, so the current reproduction should not be claimed above `core_claim`.

## Deviations from Paper

- Dataset: full MVTec3D-AD, Eyecandies, and Real3D-AD are replaced by a procedural substitute because the first objective is a budget-safe core reproduction package. The generator uses geometric defects without coloring anomaly pixels red, avoiding label leakage through rendered views.
- Rendering: Open3D high-quality rendering is replaced by deterministic orthographic point splatting with recorded point-pixel correspondence and visibility.
- Scale: 5 views and 224-pixel renderings are used instead of 9 views and 336px. The same algorithmic procedure is preserved at reduced input scale.

## What Remains

- Higher milestones would require reproducing more of the paper's public benchmark matrix, especially MVTec3D-AD/Eyecandies/Real3D-AD with the original CLIP/Open3D setup.
- Additional improvement work could tune the explicit-branch loss and prompt optimization to recover the paper's AUPRO/AP gains on the procedural substitute.
- Next submitted run uses the paper's 15-epoch training count for both PointAD and PointAD+ at the reduced data/rendering scale to test whether secondary metrics improve without changing the algorithm.

## Issues Encountered

- The public upstream repository currently implements PointAD, not PointAD+. PointAD+ components were implemented directly from the paper.
- Earlier smoke jobs exposed shape mismatches between feature-grid logits and full-resolution rendered masks; the loss now downsamples masks to the encoder feature-grid resolution.
- Continuing-agent audit found that prior scores used an explicit handcrafted geometry saliency shortcut and procedural references in `reference.json`. Both have been corrected before this submission.
- Job `8a1eeeb4-a38` produced a modest but valid primary-metric PointAD+ gain. The smaller AUPRO/AP values suggest the explicit prompt branch is still under-optimized at this reduced scale.
