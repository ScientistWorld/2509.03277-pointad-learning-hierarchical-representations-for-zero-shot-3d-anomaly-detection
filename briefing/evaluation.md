# Evaluation

Evaluation is method-agnostic. `scripts/evaluate.sh` reads prediction JSONL files and does not import from `method/`.

The expected prediction record is:

```json
{"id": "sample_id", "method": "pointad_plus", "image_score": 0.73, "point_scores": [0.1, 0.2], "param_count": 4608}
```

Metrics mirror the paper:

- `p_auroc`: point-level AUROC for anomaly localization.
- `aupro`: restricted point-region overlap area up to 30% false positive rate.
- `i_auroc`: object-level AUROC for anomaly detection.
- `ap`: object-level average precision.
- `trainable_params_k`: trainable parameter count in thousands, a constraint metric that captures the paper's prompt-learning efficiency claim.

All accuracy metrics are percentages and higher is better. The parameter metric is lower-is-better.
