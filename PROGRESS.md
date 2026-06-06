# Progress

## What Works

- Paper analysis is complete enough for the core claim.
- A scaled procedural 3D-AD dataset generator is implemented in `data/`, including multi-view images, masks, point-pixel correspondence, and per-point visibility.
- `method/` implements PointAD and PointAD+ with frozen CLIP image/text encoders, learnable hierarchical prompts encoded by CLIP's text transformer, implicit point projection, G-aggregation, geometry prompt alignment, and cross-hierarchy alignment.
- `baseline/` implements a fixed-prompt CLIP+Rendering baseline without importing the method implementation.
- `eval/` scores prediction artifacts without importing `method/`.

## Results Achieved

Previous procedural jobs showed that a CLIP-backed PointAD+ path could outperform PointAD, but the continuing audit found two integrity issues in those scores: the explicit branch mixed in a handcrafted geometry saliency detector, and `reference.json` contained reproduced procedural values instead of paper-reported values. Those prior numbers are no longer used to claim `core_claim`.

The current code removes the handcrafted geometry saliency shortcut, uses prompt similarity for the explicit branch, adds visibility-aware point-pixel aggregation, switches the baseline to fixed CLIP prompts, and restores paper Table 1/Table 5 values in `scoring/reference.json`. A new GPU job is required before advancing beyond `method_runs`.

## Deviations from Paper

- Dataset: full MVTec3D-AD, Eyecandies, and Real3D-AD are replaced by a procedural substitute because the first objective is a budget-safe core reproduction package. The generator uses geometric defects without coloring anomaly pixels red, avoiding label leakage through rendered views.
- Rendering: Open3D high-quality rendering is replaced by deterministic orthographic point splatting with recorded point-pixel correspondence and visibility.
- Scale: 5 views and 224-pixel renderings are used instead of 9 views and 336px. The same algorithmic procedure is preserved at reduced input scale.

## What Remains

- Submit and inspect the corrected CLIP-backed reproduction job.
- If PointAD+ improves over the fixed-prompt baseline and PointAD on the primary metric, update `scores.json`, `MILESTONES.md`, and this file to `core_claim`.
- Higher milestones would require reproducing more of the paper's public benchmark matrix, especially MVTec3D-AD/Eyecandies/Real3D-AD with the original CLIP/Open3D setup.

## Issues Encountered

- The public upstream repository currently implements PointAD, not PointAD+. PointAD+ components were implemented directly from the paper.
- Earlier smoke jobs exposed shape mismatches between feature-grid logits and full-resolution rendered masks; the loss now downsamples masks to the encoder feature-grid resolution.
- Continuing-agent audit found that prior scores used an explicit handcrafted geometry saliency shortcut and procedural references in `reference.json`. Both have been corrected before this submission.
