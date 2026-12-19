> Historical record from earlier iterations (pre-hardening gym: 224 px, GFLOPs metric, sphere/cube data). Superseded by HARDENING.md for the current gym.

# Verification Report

## Initial Assessment

The workspace entered final verification with a prior `core_claim` result, although the latest audit note had temporarily left `MILESTONES.md` and `action.yaml` at `method_runs` while proposing another rerun. The validated score artifacts from job `b64a45f7-913` still support `core_claim`: PointAD+ improves over PointAD on the procedural one-vs-rest zero-shot 3D task for the primary metric and all benefit metrics while keeping the reported GFLOPs essentially fixed.

I checked problem/solution separation, score definitions, train/test evaluator wiring, download portability, and root cleanliness. `python validate.py --compare` passes, including import separation, method-output evaluation, train/test independence, method-key consistency, and primary-metric discrimination.

## Issues Found

- Minor: `briefing/problem.md` and `briefing/evaluation.md` contained avoidable implementation-specific wording for a from-scratch scientist.
- Minor: `scripts/evaluate.sh` required explicit prediction paths, making the canonical evaluator less usable than the train/test evaluators.
- Minor: `eval/evaluate.py` silently overwrote duplicate prediction files with the same method key.
- Minor: generated scheduler logs and CUDA cache files were tracked by git.
- Minor: the login-node Python lacks `numpy`, so direct local execution of `scripts/evaluate.sh` fails outside the packaged container. `environment/setup.sh` installs the required dependencies, and `validate.py --compare` passes.

## Fixes Applied

- Clarified `briefing/problem.md` and `briefing/evaluation.md` so they describe the task and metric contract without method details.
- Updated `scripts/evaluate.sh` to discover packaged prediction artifacts under `outputs/` when no paths are provided.
- Added duplicate-method detection to `eval/evaluate.py`.
- Removed tracked generated `jobs/`, `.nv/`, and `trajectory/` artifacts from git tracking and added `jobs/`/`.nv/` to `.gitignore`.
- Verified the HuggingFace CLIP model endpoint used by `scripts/download.sh` resolves through redirects to HTTP 200.
- Restored `MILESTONES.md` to `core_claim` and documented that future full reproductions will use the stricter patched loss implementation.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can build on the packaged method and score against the same evaluator. From-scratch agents can use the method-agnostic data and evaluation interface without importing `method/`. The main limitation is that the benchmark uses a reduced procedural substitute rather than the paper's full public 3D anomaly datasets.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: reduced procedural substitute data only
