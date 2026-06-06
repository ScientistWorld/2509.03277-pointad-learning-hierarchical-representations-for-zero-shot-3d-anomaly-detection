# Method

The paper proposes PointAD+ for zero-shot 3D anomaly detection. It transfers CLIP-style 2D vision-language anomaly semantics to 3D point clouds by rendering each point cloud from multiple views and projecting pixel-level anomaly evidence back to points.

The implemented reproduction follows the paper's computation at reduced scale:

- frozen CLIP image and text encoders loaded from `openai/clip-vit-large-patch14`;
- learnable object-agnostic normal/abnormal context prompts encoded by CLIP's text transformer;
- implicit point scores from multi-view pixel features and point-pixel correspondence with per-point visibility masks;
- PointAD hybrid rendering losses: per-view global supervision, two-channel 3D local Dice, and two-channel 2D local focal/Dice supervision;
- PointAD+ explicit point representations from visible-view aggregated implicit features;
- G-aggregation with k-nearest 3D neighbors, Gaussian weights, and `alpha=0.5`;
- geometry prompt alignment loss from explicit point features and learned geometry prompts;
- cross-hierarchy contrastive alignment between rendering and geometry prompts;
- final PointAD+ score as an equal fusion of the implicit point anomaly score and the explicit geometry-prompt score, plus global rendering evidence for image-level scoring.

The standard script trains PointAD first and initializes PointAD+ rendering prompts from that PointAD checkpoint before optimizing the added explicit hierarchy. The original paper uses frozen open_clip `ViT-L/14@336px`, 9 Open3D renderings, prompt length 12, 15 epochs, batch size 4, and `k=10`. This environment keeps CLIP, prompt length 12, and `k=10`, but uses 224px renderings, 5 views, and a procedural dataset so the benchmark can run within the available budget.
