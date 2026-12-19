> Historical record from earlier iterations (pre-hardening gym: 224 px, GFLOPs metric, sphere/cube data). Superseded by HARDENING.md for the current gym.

# Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. Train calls `eval.train.evaluate` and writes `scoring/scores_train.json`; test calls `eval.test.evaluate` and writes `scoring/scores_test.json`.
- Confirmed neither split script hardcodes a method name. Both enumerate prediction JSONL files from `outputs/` when no explicit files are passed.
- Confirmed the split evaluators read method-produced prediction artifacts and do not import from `method/`.
- Grepped `eval/train/` and `eval/test/` for cross-imports; none were present.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both split scripts.

## Changed

- Added `category_p_auroc` and `category_i_auroc` to both split evaluators and to `scoring/reference.json`.
- Added metric descriptions for every active metric in `scoring/reference.json`.
- Added a `slice` marker to train/test score payloads so downstream artifacts identify which split produced them.
- Changed the test selector salt so the hidden test slice is not the direct complement implied by the visible train selector.

## Why These Changes Sharpen the Split

- The paper's claim is zero-shot 3D anomaly detection over unseen object categories with both detection and localization benefits under a compute constraint. Overall AUROC/AP can be gamed by doing well on only one procedural object type; category-balanced metrics penalize that shortcut.
- The previous test split used the same salt and the opposite half of each category/label group, which made the likely hidden set easy to infer from the train code. The test split now uses an independent held-out selector while preserving the same stratified sample count and metric contract.
- The GFLOPs metric remains a machine-independent constraint metric rather than wall-clock speed.

## Runtime Concerns for the Runner

- Category-balanced metrics require each evaluated split to contain both normal and anomalous samples per category. The current stratified selectors should satisfy that with the existing procedural manifest; if the dataset is regenerated at a much smaller size, verify these metrics do not become `NaN`.
- The test split may overlap some train-slice sample IDs because it uses an independent hidden selector rather than an explicit complement. This is intentional to avoid a visible complement leak, but it means the train/test gap comes from hidden sample selection and category-balanced metrics rather than a fully disjoint partition.
- Evaluators require prediction JSONL files to include all IDs selected by each split plus `image_score`, `point_scores`, `method`, and `gflops`.
