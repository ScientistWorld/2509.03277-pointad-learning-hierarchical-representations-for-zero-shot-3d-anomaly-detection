# Method

PointAD+ (and PointAD, its rendering-layer-only predecessor), as implemented in `method/`:

- **Rendering** (`data/render.py`): 9 views per cloud by rotating about the X axis at -4pi/5 ... 4pi/5, 336x336, white background, density-adaptive lit point splats; per view the pixel coordinates of every point and a z-buffer visibility mask.
- **Frozen CLIP ViT-L/14@336** (HuggingFace `openai/clip-vit-large-patch14-336`). Local patch features follow AnomalyCLIP's DPAM refinement (V-V attention path in the last 19 blocks, no FFN), as the paper does; the global feature is the CLS token.
- **Learned prompts**: 12 learnable word embeddings each for `[V] object` / `[W] damaged object` (rendering layer) and `[V] point cloud` / `[W] damaged point cloud` (geometry layer).
- **Rendering layer (PointAD)**: pixel anomaly maps (bilinear upsampling of patch-text similarity, softmax at temperature 0.07), projected to points and averaged over the views in which a point is visible (implicit point scores). Loss: 3D global MIL CE + 3D local Dice + per-view 2D global CE + 2D local focal + Dice (Eqs. 6, 11-14).
- **Geometry layer (PointAD+)**: explicit point features = mean of the point's pixel features over visible views, G-aggregation over k=10 nearest neighbours with Gaussian weights (sigma=1) and alpha=0.5 (Eqs. 3-5); Dice loss against point labels (Eq. 17); symmetric cross-hierarchy contrastive alignment of the four text embeddings (Eq. 18); total Eq. 19.
- **Inference**: point map G_sigma(0.5 implicit + 0.5 explicit) (PointAD: G_sigma(implicit)), with G_sigma a Gaussian filter over each point's 16 nearest neighbours; object score 0.5 mean-over-views global probability + 0.5 max of the point map.
- **Training**: Adam (betas 0.5, 0.999), lr 1e-3, 15 epochs, batch 4, seed 11; PointAD and PointAD+ are each trained from scratch. Only the prompts train, so the frozen visual features of the training clouds are computed once per run. Runs are deterministic (bit-identical predictions on rerun).

Scaled down from the paper: 4096 points per cloud, a procedural substitute instead of MVTec3D-AD, and a numpy splat renderer instead of Open3D. Not reproduced: AnomalyCLIP's deep text prompts (the paper specifies only the 12 word embeddings), RGB fusion, and the Eyecandies / Real3D-AD / cross-dataset settings.

Baseline `baseline/clip_rendering.py`: the same rendering, projection and scoring with untrained prompts `A photo of a normal/anomalous {category}.` and CLIP's plain patch tokens.
