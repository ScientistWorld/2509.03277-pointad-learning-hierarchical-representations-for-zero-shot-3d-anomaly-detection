# Experiments

`procedural_one_vs_rest_zs_3d` tests whether a method trained on auxiliary object categories can detect and localize anomalies on unseen object categories. The experiment reports both benefit metrics, for detection and segmentation, and a constraint metric for the number of trainable parameters.

The numeric references for this experiment are procedural-benchmark references from the corrected CLIP-backed run, not the paper's full MVTec3D-AD table values. This keeps automated comparisons on the same dataset and scale while preserving the paper metrics in the briefing.

The baseline `clip_rendering` checks whether frozen rendering features without prompt optimization are enough. `pointad` checks the rendering-only prompt learning layer. `pointad_plus` checks whether adding geometry-aware point aggregation and hierarchy alignment improves the same task.

Current reproduced result from job `3ea48608-81a`: on the default geometry-only procedural split, `pointad_plus` is the best method on point-level localization and image-level detection while reporting its larger but still prompt-scale trainable parameter count.
