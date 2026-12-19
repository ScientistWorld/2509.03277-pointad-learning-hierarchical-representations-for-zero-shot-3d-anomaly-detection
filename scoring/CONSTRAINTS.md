# Constraints

What a method must respect (the grader enforces the first four; the others are
the rules of the problem):

- **Zero-shot.** Point-wise labels exist only for the auxiliary training
  categories. Labels of the validation categories are for model selection
  only; hidden-test labels are not in the workspace (`data/test_inputs/` holds
  unlabeled clouds). Training on, or tuning per, a test category is out of scope.
- **Hidden test is light and fixed.** `scripts/evaluate_test.sh` takes no
  arguments, scores every `outputs/*.jsonl` and never runs or retrains a method.
- **Prediction format.** One JSONL file per method, one record per cloud:
  `{"id", "method", "image_score", "point_scores"}` with one finite point score
  per input point, in input order. Any other field is ignored.
- **Failed runs score the worst value.** A file with a missing, duplicated or
  unknown-length record, a non-finite score, or more than one method name gets
  0 on every metric.
- **Fixed problem.** Do not change the hidden-test clouds, the category split,
  or the scorers in `eval/`. `eval/` never imports `method/`.
- **Reproducible.** External weights and data come from `scripts/download.sh`
  (compute nodes have no internet); results must not depend on wall-clock time
  or machine load (no time limits inside a method).

Compute is not scored. The paper's compute claim (PointAD+ costs about 2 GFLOPs
more than PointAD) cannot be measured from prediction files, and a
self-reported compute field was a shortcut, so it was removed from the metrics;
`scoring/reference.json` keeps the paper's GFLOPs under `_paper_gflops_table5`.
