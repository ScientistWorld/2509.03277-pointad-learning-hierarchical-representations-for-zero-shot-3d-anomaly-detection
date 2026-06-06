# Progress

## What Works

- Paper analysis is complete enough for the core claim.
- A scaled procedural 3D-AD dataset generator is implemented in `data/`.
- `method/` implements PointAD and PointAD+ with frozen image features, learnable hierarchical prompts, implicit point projection, G-aggregation, and cross-hierarchy alignment.
- `baseline/` implements a CLIP+Rendering-style baseline.
- `eval/` scores prediction artifacts without importing `method/`.

## Results Achieved

No compute job has completed yet. The first job will train PointAD and PointAD+ and write `scoring/scores.json`.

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
