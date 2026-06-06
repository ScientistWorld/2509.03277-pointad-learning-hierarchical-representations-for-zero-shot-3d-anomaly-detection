# Method

The paper proposes PointAD+ for zero-shot 3D anomaly detection. It transfers CLIP-style 2D vision-language anomaly semantics to 3D point clouds by rendering each point cloud from multiple views and projecting pixel-level anomaly evidence back to points.

The implemented reproduction follows the paper's computation at reduced scale:

- frozen CLIP image and text encoders loaded from `openai/clip-vit-large-patch14`;
- learnable object-agnostic normal/abnormal context prompts encoded by CLIP's text transformer;
- implicit point scores from multi-view pixel features and point-pixel correspondence;
- PointAD hybrid rendering losses: 3D global, 3D local, 2D global, and 2D local;
- PointAD+ explicit point representation from mean aggregated implicit features plus fixed-scale local geometric saliency;
- G-aggregation with k-nearest 3D neighbors, Gaussian weights, and `alpha=0.5`;
- geometry prompt alignment loss;
- cross-hierarchy contrastive alignment between rendering and geometry prompts;
- final PointAD+ score as a weighted fusion of the implicit point anomaly score and the explicit geometry score plus global rendering evidence.

The standard script trains PointAD first and initializes PointAD+ rendering prompts from that PointAD checkpoint before optimizing the added explicit hierarchy. The original paper uses frozen open_clip `ViT-L/14@336px`, 9 Open3D renderings, prompt length 12, 15 epochs, batch size 4, and `k=10`. This environment keeps CLIP, prompt length 12, and `k=10`, but uses the 224px ViT-L/14 CLIP checkpoint, 5 rendered views, and a procedural dataset so the benchmark can run within the available budget.
