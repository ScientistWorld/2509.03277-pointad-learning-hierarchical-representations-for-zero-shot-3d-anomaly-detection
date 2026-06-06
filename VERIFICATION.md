# Verification Report

## Initial Assessment

The workspace entered final verification at `core_claim`. The claimed milestone is justified: the implemented method runs end-to-end, uses the paper's actual computational ingredients at reduced scale, and the scored results show the proposed variant improving over the included baseline variants on the procedural zero-shot 3D anomaly task while reporting a machine-independent compute constraint.

## Issues Found

- Minor: the canonical evaluator and `scores.json` initially lagged behind the train/test evaluators and omitted the category-balanced anti-shortcut metrics declared in `reference.json`.
- Minor: several method-agnostic documentation files used solution-specific vocabulary that was inappropriate for from-scratch scientist agents.

## Fixes Applied

- Updated `eval/evaluate.py` so `scripts/evaluate.sh` emits `category_p_auroc` and `category_i_pairwise`, rejects mixed-method prediction files, and averages per-sample `gflops`.
- Updated `scripts/run.sh` to regenerate canonical, train, and test score files and run `python validate.py --compare`.
- Cleaned `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, and `scoring/CONSTRAINTS.md` to keep from-scratch problem/evaluation context method-agnostic.
- Ran CPU job `5ec790ed-fac`; it completed with exit code 0 and validation passed. The refreshed `scores.json`, `scores_train.json`, and `scores_test.json` include all scored metrics.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can build on the packaged method and score against the same evaluator. From-scratch agents can use the method-agnostic data and evaluation interface without importing `method/`. The main limitation is that the benchmark uses a reduced procedural substitute rather than the paper's full public 3D anomaly datasets.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: reduced procedural substitute data only
