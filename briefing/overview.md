# Overview

PointAD+ (arXiv 2509.03277) does zero-shot 3D anomaly detection with a frozen CLIP model: point clouds are rendered from several views, pixel-level anomaly evidence is projected back to the points, and hierarchical learned prompts (rendering and geometry layers, aligned with each other) are trained on auxiliary categories and applied to unseen ones.

This gym packages the problem on a procedural substitute for MVTec3D-AD: two labeled auxiliary categories, three labeled validation categories and four hidden-test categories, a hidden-test grader (`scripts/evaluate_test.sh`), a visible scorer (`scripts/evaluate_train.sh`), the reproduced PointAD and PointAD+ and an untrained CLIP+Rendering baseline.
