# Progress

## What Works

- Paper analysis is complete enough for the core claim.
- A scaled procedural 3D-AD dataset generator is implemented in `data/`.
- `method/` implements PointAD and PointAD+ with frozen image features, learnable hierarchical prompts, implicit point projection, G-aggregation, and cross-hierarchy alignment.
- `baseline/` implements a CLIP+Rendering-style baseline.
- `eval/` scores prediction artifacts without importing `method/`.

## Results Achieved

Job `efef0a3a-bd2` generated the procedural dataset, trained PointAD and PointAD+ for 4 epochs each, wrote predictions, and passed `python validate.py --compare`.

Current reproduced scores on `procedural_one_vs_rest_zs_3d` from job `98b2019b-544`:

| Method | p-AUROC | AUPRO | I-AUROC | AP | Trainable params (K) |
|---|---:|---:|---:|---:|---:|
| CLIP+Rendering-style baseline | 36.59 | 7.70 | 57.64 | 59.47 | 0.000 |
| PointAD | 72.68 | 39.97 | 60.42 | 60.70 | 2.304 |
| PointAD+ | 67.40 | 32.20 | 49.83 | 53.73 | 4.608 |

This reaches `method_runs`, not `core_claim`: the paper's algorithmic path executes end-to-end, but PointAD+ does not yet improve over PointAD on the primary point-level metrics.

## Deviations from Paper

- Dataset: full MVTec3D-AD, Eyecandies, and Real3D-AD are replaced by a procedural substitute because they are not present in the shared cache and the first objective is a budget-safe core reproduction.
- Encoder: frozen open_clip `ViT-L/14@336px` is replaced by deterministic frozen local descriptors over color, foreground, edges, and image coordinates. The reproduction preserves frozen visual features and prompt-only learning but reduces scale.
- Rendering: Open3D high-quality rendering is replaced by deterministic orthographic point splatting with recorded point-pixel correspondence.
- Scale: 5 views and 224-pixel renderings are used instead of 9 views and 336px.

## What Remains

- Inspect the next scored run after rebalancing PointAD+ fused-score supervision and explicit/contrastive loss weights.
- If PointAD+ still does not clearly beat the baseline and PointAD, adjust procedural anomaly geometry or the compact explicit representation and resubmit.
- Expand toward real public datasets if download and runtime budget allow.

## Issues Encountered

- The public upstream repository currently implements PointAD, not PointAD+. PointAD+ components were implemented directly from the paper.
- Job `1e16ec38-ad7` failed because the 2D local loss compared feature-grid logits against full-resolution rendered masks. The loss now downsamples rendered masks to the encoder feature-grid resolution before focal and dice loss computation.
- Job `efef0a3a-bd2` completed, but scores showed the initial scaled frozen encoder and explicit branch were too weak to support the core claim.
- Job `98b2019b-544` completed and improved PointAD substantially, but PointAD+ still lagged PointAD. The next run adds fused point-map supervision, downweights the compact contrastive term, uses explicit geometry as a smaller correction to the implicit score, and initializes PointAD+ rendering prompts from the trained PointAD checkpoint.
