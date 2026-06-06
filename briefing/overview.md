# Overview

PointAD+ learns hierarchical prompts for zero-shot 3D anomaly detection. It combines rendering-based implicit point anomaly evidence with geometry-aware explicit point representations, then aligns both prompt hierarchies so the model can generalize to unseen object categories.

This reproduction packages a scaled benchmark with procedural 3D defects, PointAD and PointAD+ implementations, a CLIP+Rendering-style baseline, and a standalone evaluator for the paper's detection, localization, and efficiency metrics.
