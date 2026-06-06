# Problem Definition

The task is zero-shot 3D anomaly detection. A method receives labeled auxiliary 3D point clouds from some object categories and must detect anomalous objects and localize anomalous points in unseen object categories.

Inputs are point coordinates plus point-wise training labels on auxiliary categories. At test time the evaluator provides only point clouds from held-out categories and the method must output:

- an image/object-level anomaly score for each point cloud;
- a point-level anomaly score for every point.

This workspace uses a procedural 3D anomaly dataset as a scaled substitute for the paper's full MVTec3D-AD/Eyecandies/Real3D-AD assets. The substitute keeps the problem structure: train categories are disjoint from test categories, objects have both normal and locally deformed anomalous instances, and every sample includes point-wise labels and multi-view rendering correspondences.
