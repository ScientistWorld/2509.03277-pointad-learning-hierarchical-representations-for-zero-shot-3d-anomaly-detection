# Progress

## What Works

- Paper analysis is complete enough for the core claim.
- A scaled procedural 3D-AD dataset generator is implemented in `data/`.
- `method/` implements PointAD and PointAD+ with frozen image features, learnable hierarchical prompts, implicit point projection, G-aggregation, and cross-hierarchy alignment.
- `baseline/` implements a CLIP+Rendering-style baseline.
- `eval/` scores prediction artifacts without importing `method/`.

## Results Achieved

The first compute job generated the procedural dataset, then failed during PointAD training before producing predictions or scores.

## Deviations from Paper

- Dataset: full MVTec3D-AD, Eyecandies, and Real3D-AD are replaced by a procedural substitute because they are not present in the shared cache and the first objective is a budget-safe core reproduction.
- Encoder: frozen open_clip `ViT-L/14@336px` is replaced by a smaller frozen convolutional encoder. The reproduction preserves frozen visual features and prompt-only learning but reduces scale.
- Rendering: Open3D high-quality rendering is replaced by deterministic orthographic point splatting with recorded point-pixel correspondence.
- Scale: 5 views and 224-pixel renderings are used instead of 9 views and 336px.

## What Remains

- Run the first compute job.
- Inspect scores and, if PointAD+ does not clearly beat the baseline and PointAD, adjust training scale or procedural difficulty and resubmit.
- Expand toward real public datasets if download and runtime budget allow.

## Issues Encountered

- The public upstream repository currently implements PointAD, not PointAD+. PointAD+ components were implemented directly from the paper.
- Job `1e16ec38-ad7` failed because the 2D local loss compared feature-grid logits against full-resolution rendered masks. The loss now downsamples rendered masks to the encoder feature-grid resolution before focal and dice loss computation.
- The next smoke run uses 4 epochs per variant to fit the test queue while still exercising the full PointAD and PointAD+ training/inference/evaluation path.
