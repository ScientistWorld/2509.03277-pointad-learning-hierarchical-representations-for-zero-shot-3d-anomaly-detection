# Problem Definition

Zero-shot 3D anomaly detection. A method gets labeled point clouds of a few auxiliary object categories (every point labeled normal or anomalous) and must, for point clouds of object categories it has never seen:

- give each point cloud an object-level anomaly score;
- give every point of the cloud a point-level anomaly score.

Inputs are bare point coordinates (no colour or normals). All clouds are centred and scaled to unit maximum radius, randomly posed, slightly jittered and quantised, so pose, scale and noise carry no label information.

The data is a procedural substitute for MVTec3D-AD (which is not obtainable here). Each category is a parametric object family (for example a vase, a box, a bottle, a tire, a potato) whose instances differ in shape, design details and pose. About 80% of the instances carry one or two local surface defects of random type, size and depth; the rest are defect-free. The defect-free variability of each family (ribs, threads, treads, natural dimples, ...) is what makes the problem non-trivial: a method has to tell defects from normal structure on objects it has not seen.

Splits:

- `train`: 2 auxiliary categories x 60 clouds, point labels available;
- `val`: 3 held-out categories x 32 clouds, labels available for model selection only;
- hidden test: 4 further categories x 60 clouds, unlabeled clouds in `data/test_inputs/`.
