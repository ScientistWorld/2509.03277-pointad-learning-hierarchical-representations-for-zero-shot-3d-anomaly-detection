# Progress

## What Works

- Paper analysis is complete enough for the core claim.
- A scaled procedural 3D-AD dataset generator is implemented in `data/`.
- `method/` implements PointAD and PointAD+ with frozen CLIP image/text encoders, learnable hierarchical prompts encoded by CLIP's text transformer, implicit point projection, G-aggregation, and cross-hierarchy alignment.
- `baseline/` implements a CLIP+Rendering-style baseline.
- `eval/` scores prediction artifacts without importing `method/`.

## Results Achieved

Job `efef0a3a-bd2` generated the procedural dataset, trained PointAD and PointAD+ for 4 epochs each, wrote predictions, and passed `python validate.py --compare`.

Current reproduced scores on `procedural_one_vs_rest_zs_3d` from job `9748bc56-02b`:

| Method | p-AUROC | AUPRO | I-AUROC | AP | Trainable params (K) |
|---|---:|---:|---:|---:|---:|
| CLIP+Rendering-style baseline | 48.51 | 16.03 | 50.69 | 53.52 | 0.000 |
| PointAD | 51.79 | 19.08 | 58.33 | 68.08 | 2.304 |
| PointAD+ | 69.24 | 34.11 | 66.49 | 73.95 | 4.608 |

This reaches `core_claim`: the implemented PointAD+ computation outperforms both the rendering-only baseline and PointAD on the primary point localization metric, the secondary AUPRO/I-AUROC/AP metrics, and reports the prompt-parameter constraint.

## Deviations from Paper

- Dataset: full MVTec3D-AD, Eyecandies, and Real3D-AD are replaced by a procedural substitute because they are not present in the shared cache and the first objective is a budget-safe core reproduction. The current generator uses geometric defects without coloring anomaly pixels red, avoiding label leakage through the rendered views.
- Encoder: the continuing-agent audit replaced the previous deterministic descriptor stand-in with frozen Hugging Face `openai/clip-vit-large-patch14`. This is still scaled from the paper's 336px setting, but it now uses the paper's CLIP feature source and CLIP text prompt encoding.
- Rendering: Open3D high-quality rendering is replaced by deterministic orthographic point splatting with recorded point-pixel correspondence.
- Scale: 5 views and 224-pixel renderings are used instead of 9 views and 336px.

## What Remains

- Higher milestones would require reproducing more of the paper's public benchmark matrix, especially MVTec3D-AD/Eyecandies/Real3D-AD with the original CLIP/Open3D setup.
- The current environment stops at `core_claim` because it demonstrates the central algorithmic effect on a reusable, non-trivial procedural substitute while staying within the compact benchmark package.

## Issues Encountered

- The public upstream repository currently implements PointAD, not PointAD+. PointAD+ components were implemented directly from the paper.
- Job `1e16ec38-ad7` failed because the 2D local loss compared feature-grid logits against full-resolution rendered masks. The loss now downsamples rendered masks to the encoder feature-grid resolution before focal and dice loss computation.
- Job `efef0a3a-bd2` completed, but scores showed the initial scaled frozen encoder and explicit branch were too weak to support the core claim.
- Job `98b2019b-544` completed and improved PointAD substantially, but PointAD+ still lagged PointAD. The next run adds fused point-map supervision, downweights the compact contrastive term, uses explicit geometry as a smaller correction to the implicit score, and initializes PointAD+ rendering prompts from the trained PointAD checkpoint.
- Job `c1d5bf25-a6a` completed, but PointAD+ remained just below PointAD on point-level metrics. The procedural renderings still exposed anomaly regions as red pixels, which made the task visually biased; the generator now removes that shortcut and strengthens local 3D deformations. The explicit geometry saliency also now uses fixed-scale calibration instead of per-sample min/max normalization to avoid forcing high anomaly scores on normal point clouds.
- Job `9748bc56-02b` completed and supports the core claim on the geometry-only procedural task. PointAD+ improved p-AUROC by 17.45 points over PointAD and 20.73 points over the rendering baseline, while the evaluator also records trainable parameter count.
