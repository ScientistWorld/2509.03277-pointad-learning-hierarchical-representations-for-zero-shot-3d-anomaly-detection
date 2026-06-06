# Evaluation

Evaluation is method-agnostic. `scripts/evaluate.sh` reads prediction JSONL files and does not import from `method/`.

The expected prediction record is:

```json
{"id": "sample_id", "method": "candidate_method", "image_score": 0.73, "point_scores": [0.1, 0.2], "gflops": 409.47}
```

Metrics mirror the paper:

- `p_auroc`: point-level AUROC for anomaly localization.
- `aupro`: restricted point-region overlap area up to 30% false positive rate.
- `i_auroc`: object-level AUROC for anomaly detection.
- `ap`: object-level average precision.
- `category_p_auroc`: mean per-category point-level AUROC, used to penalize methods that localize defects on only one held-out object type.
- `category_i_pairwise`: mean per-category anomalous-versus-normal score separation after split-level normalization.
- `gflops`: machine-independent compute constraint reported by each prediction artifact.

All detection/localization metrics are percentages and higher is better. GFLOPs is lower-is-better.

## Reference Values

`scoring/reference.json` stores the paper-reported one-vs-rest 3D anomaly detection values and machine-independent compute costs. This workspace evaluates the same scientific quantities on a reduced procedural substitute. The machine-readable primary metric is `i_auroc`, because it remains numerically comparable under the reduced data scale; local segmentation metrics and category-balanced metrics are still scored as secondary targets.
