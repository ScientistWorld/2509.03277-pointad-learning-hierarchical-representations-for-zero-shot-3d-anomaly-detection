# Evaluation

Evaluation is method-agnostic: the scorers read prediction files only.

Write one JSONL file per method to `outputs/`, one record per cloud (val and test clouds may share a file):

```json
{"id": "test_0123abcd4567", "method": "my_method", "image_score": 0.73, "point_scores": [0.10, 0.20, ...]}
```

`point_scores` has one finite number per input point, in input order. Other fields are ignored. Only the ranking of scores matters.

Metrics (percentages, higher is better), each computed per category and averaged over categories:

- `p_auroc` (primary): point-level AUROC;
- `aupro`: per-region overlap (PRO) integrated up to 30% point false-positive rate, normalised to 100 (random about 15, perfect 100);
- `i_auroc`: object-level AUROC;
- `ap`: object-level average precision (about 80% of objects are anomalous, so its floor is about 80).

Rank weights (`scoring/reference.json`): p_auroc 1.0, aupro 1.0, i_auroc 1.0, ap 0.5.

Scripts:

- `scripts/evaluate_test.sh` (no arguments): the hidden test; scores every `outputs/*.jsonl` into `scoring/scores_test.json`. A stale scores file is deleted first. A file with missing or duplicated ids, a wrong number of point scores, a non-finite value or several method names scores 0 on every metric.
- `scripts/evaluate_train.sh`: the same metrics on the labeled validation categories, into `scoring/scores_train.json` (`scripts/evaluate.sh` writes the same into `scoring/scores.json`).

## Reference Values

`scoring/reference.json` keeps the paper's MVTec3D-AD one-vs-rest numbers. This gym measures the same quantities on the procedural substitute; its own reference values are in `scoring/scores_test.json` and `scoring/scores_train.json`.
