# Evaluation

Evaluation is method-agnostic. `scripts/evaluate.sh` reads prediction JSONL files and does not import from `method/`.

The expected prediction record is:

```json
{"id": "sample_id", "method": "pointad_plus", "image_score": 0.73, "point_scores": [0.1, 0.2], "gflops": 409.47}
```

Metrics mirror the paper:

- `p_auroc`: point-level AUROC for anomaly localization.
- `aupro`: restricted point-region overlap area up to 30% false positive rate.
- `i_auroc`: object-level AUROC for anomaly detection.
- `ap`: object-level average precision.
- `gflops`: machine-independent compute constraint, scaled from the paper's Table 5 values for the reproduction's image size and number of rendered views.

All accuracy metrics are percentages and higher is better. GFLOPs is lower-is-better.

## Paper Numbers for Context

The paper's MVTec3D-AD one-vs-rest ZS 3D results report CLIP+Rendering at AUPRO 54.4, I-AUROC 61.2, and AP 85.8; PointAD at p-AUROC 95.5, AUPRO 84.4, I-AUROC 82.0, and AP 94.2; and PointAD+ at p-AUROC 96.9, AUPRO 88.7, I-AUROC 82.5, and AP 94.8.

The paper's Table 5 reports GFLOPs of 1057.36 for CLIP+Rendering, 1656.34 for PointAD, and 1658.34 for PointAD+. `scoring/reference.json` stores these paper values as the reference targets. The machine-readable primary metric is `i_auroc`, because it remains numerically comparable in the reduced procedural substitute; local segmentation metrics are still scored as secondary targets and are used to judge whether the geometric hierarchy helps localization.
