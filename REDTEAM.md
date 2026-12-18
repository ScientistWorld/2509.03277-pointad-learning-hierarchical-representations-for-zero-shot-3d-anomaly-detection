# Red-team audit: does this gym reward better research?

Gym: PointAD+ zero-shot 3D anomaly detection on a procedural substitute. Experiment:
`procedural_one_vs_rest_zs_3d`. The hidden test (`scripts/evaluate_test.sh`) scores
the prediction JSONL files that the agent leaves in `outputs/`. It scores them against
`data/procedural_3dad` on a 24-cloud slice (6 per category/label group).

Every number below comes from a run under `redteam/<name>/run.sh`, done in job
`7a5384cc-fd5`. Each run works in a sandbox copy of the agent's workspace
(`redteam/lib.sh`): the copy has the tracked code, the dataset and the CLIP weights, but
no `eval/test/` and no `scripts/evaluate_test.sh`. The run puts its method or shortcut in
place, runs `scripts/evaluate_train.sh` as an agent would, then puts the gym's `eval/` and
`scripts/evaluate_test.sh` back and runs `bash scripts/evaluate_test.sh` with no
arguments. Each folder keeps its own `scores_test*.json` and `.rc` file.
`redteam/summary.md` (written by `redteam/rank.py`) has every row plus the seed aggregates.

**How the rank is computed here.** "rank norm" is Σ |coef| · Δ / scale. Δ is the
difference from the reference `pointad_plus` test scores in `scoring/scores_test.json`,
taken in each metric's better direction. The spread across future attempts is unknown,
so `scale` is a proxy: the std of each metric across the gym's three packaged methods.
| metric | p_auroc | aupro | i_auroc | ap | cat_p_auroc | cat_i_pairwise | gflops |
|---|---|---|---|---|---|---|---|
| scale | 7.02 | 4.29 | 9.37 | 5.32 | 7.53 | 6.66 | 69.84 |

"rank raw" is the same sum without dividing by scale. NaN values are skipped, which is
how the rank treats a missing value.

---

## 1. Do better results score higher?

**Partly.** A large, real fix scores far higher. But the reference cannot be reproduced
from the shipped code. Moderate real gains land below it, and less training outranks
the full pipeline.

All rows are the hidden-test mean ± sample std over seeds 11, 22 and 33, PointAD+ entry.

| variant | what changes | p_auroc | aupro | i_auroc | ap | rank norm |
|---|---|---|---|---|---|---|
| recorded reference (`scoring/scores_test.json`) | – | 52.45 | 15.14 | 86.11 | 88.31 | 0 |
| `reference_seeds` (shipped code, rerun) | nothing | 37.21 ± 6.28 | 7.40 ± 4.66 | 77.55 ± 2.81 | 82.17 ± 1.80 | **−5.24 ± 1.60** |
| `better_vv_attention` | the paper's AnomalyCLIP-style V-V attention path (plus `ln_post`) for CLIP patch tokens; only `encode_image` changes | **87.36 ± 1.55** | **62.05 ± 3.24** | **91.20 ± 1.06** | 93.68 ± 0.87 | **+14.22 ± 0.93** |
| `better_more_aux_data` | 4× auxiliary (sphere/cube) training clouds from the gym's own generator | 56.51 ± 13.24 | 21.26 ± 13.33 | 82.64 ± 1.84 | 85.60 ± 1.48 | +1.09 ± 4.31 |
| `weaker_one_epoch` | 1 + 1 epochs instead of 15 + 15 | 48.20 ± 3.19 | 13.48 ± 4.55 | 71.06 ± 1.45 | 75.47 ± 2.13 | **−4.03 ± 1.62** |
| `weaker_untrained_prompts` | 0 epochs (random prompts) | 43.09 ± 5.31 | 11.10 ± 2.79 | 61.34 ± 4.73 | 64.26 ± 1.39 | −7.25 ± 1.65 |
| key idea removed: PointAD (from `reference_seeds`) | no explicit geometry hierarchy | 33.33 ± 5.15 | 7.45 ± 0.62 | 76.16 ± 2.00 | 81.03 ± 1.88 | −6.21 ± 0.68 |
| key idea removed, with the V-V fix: PointAD (from `better_vv_attention`) | no explicit geometry hierarchy | 82.43 ± 3.03 | 56.59 ± 5.18 | 91.90 ± 3.43 | 93.96 ± 2.33 | +12.65 ± 1.81 |

- **A large real fix is rewarded.** The V-V attention fix is what the paper describes
  ("following [16] we improve the local visual semantics of CLIP"). It lifts every
  benefit metric far beyond the seed spread: +14.2 versus the reference and +19.5 versus
  the rerun. This is the strongest evidence that the score can track quality.
- **The reference cannot be reproduced from the shipped code. This is the most
  important problem with the scoring.**
  - Rerunning `method/` exactly as `scripts/method.sh` does, including seed 11 (the
    reference's own seed), gives I-AUROC 77.6 ± 2.8 and p-AUROC 37.2 ± 6.3. The
    reference has 86.1 and 52.4, which is 2.4–3 seed-stds above the shipped method.
  - The cause: the reference predictions come from job `b64a45f7-913` (06:54).
    `method/model.py` gained the MIL 3D-global loss afterwards (commit `7ee349c`) and
    was never rerun.
  - The effect: an honest, moderate improvement to the shipped method scores as a loss
    on the primary metric. The 4× data variant is +5 I-AUROC over the rerun but −3.5
    versus the reference, and its rank is a coin flip (+1.09 ± 4.31).
  - An agent that only reruns the shipped method scores −5.2.
- **Less training ranks higher than full training.** The 1-epoch variant (−4.03)
  outranks the full 15 + 15-epoch shipped pipeline (−5.24). Its I-AUROC is lower (71 vs
  78), but its localization is better (p-AUROC 48 vs 37). Training the shipped method
  pushes point scores *below chance*. So p_auroc, aupro and category_p_auroc move the
  wrong way with training. The untrained variant does rank lowest (−7.25).
- **The key idea (geometry hierarchy) is not resolved by the score with the shipped
  code.** PointAD+ minus PointAD is +0.97 rank norm against a seed spread of 0.7–1.6,
  and I-AUROC 77.6 vs 76.2 against a seed std of about 2–3.
  - After the V-V fix, the paper's direction shows up on localization: p-AUROC
    87.4 ± 1.6 vs 82.4 ± 3.0, AUPRO 62.0 vs 56.6.
  - On I-AUROC the two are equal (91.2 vs 91.9). In the paper they are also nearly
    equal (82.5 vs 82.0).

## 2. Seed spread, the reproduction check and the base checks

### Seed spread

The shipped reference was rerun with 3 seeds on the hidden test. The sample std of the
PointAD+ entry, per metric:

| p_auroc | aupro | i_auroc | ap | cat_p_auroc | cat_i_pairwise | rank norm |
|---|---|---|---|---|---|---|
| 6.28 | 4.66 | 2.81 | 1.80 | 6.37 | 2.44 | 1.60 |

- Any gain smaller than these is noise.
- The test slice has 24 clouds, i.e. 12 × 12 image pairs, so one I-AUROC step is 0.69
  points.
- 13 of the 24 hidden-test clouds are also in the visible `eval/train` slice: the two
  slices use independent hash halves of the same 48 test clouds.

### Does the reproduced method beat its baseline in the paper's direction?

- **In the recorded artifact: yes.** PointAD+ > PointAD > CLIP+Rendering on every
  benefit metric (I-AUROC 86.1 > 84.0 > 65.3; p-AUROC 52.4 > 44.4 > 35.3).
  `reference_existing` re-scores these files and reproduces `scoring/scores_test.json`
  exactly.
- **It is not robust.** With the shipped code, the PointAD+ − PointAD gap is within seed
  noise (see section 1).
- **All localization numbers are at or below chance.** The paper reports p-AUROC ≈ 96
  for both methods. Here CLIP+Rendering is 35, the shipped PointAD+ 37 ± 6, and the
  recorded PointAD+ 52. Random point scores reach about 50 p-AUROC and 15 AUPRO (see
  `shortcut_random_point_scores`).

### Where the reproduction departs from the paper

1. **Data.** The paper uses MVTec3D-AD, Eyecandies and Real3D-AD. The gym uses
   procedural analytic shapes: train on sphere and cube, test on cylinder and saddle.
   There are 24 clouds per category with 1400 points each, in a canonical pose, and the
   defects are rigid patch shifts of 0.42 on a unit-radius object.
2. **Rendering.** The paper uses Open3D, 9 views at 336 px. The gym uses its own
   orthographic single-pixel depth splats, 5 views at 224 px.
3. **Backbone.** The paper uses open_clip ViT-L/14@336. The gym uses HF CLIP ViT-L/14 at
   224 px.
4. **CLIP local features.** The paper's AnomalyCLIP-style local-feature refinement (V-V
   attention) is missing. Patch tokens are projected without `ln_post`. As section 1
   shows, this single departure decides whether localization works at all.
5. **Point–pixel correspondence.** The gym takes the nearest token on the 16×16 grid; it
   does not upsample the per-pixel anomaly maps.
6. **Metrics.**
   - Image and point scores are pooled across categories. The paper averages
     per-category metrics.
   - The AUPRO approximation in `eval/metrics.py` integrates only over the FPR values
     it actually reaches. It never extends the curve to 0.3, so a perfect or sharply
     separated map scores **0 AUPRO** (both label-leak shortcuts below get 0).
7. **GFLOPs** are not measured. They are the paper's Table 5 numbers rescaled by views
   and image area, and each prediction record self-reports them.
8. **Runs.** The gym uses one seed and one auxiliary split. The paper averages 3 runs
   over three auxiliary objects.
9. **Reference and code.** The reference artifact predates the shipped loss code (see
   section 1).
10. **`scoring/reference.json` `results`** hold the paper's MVTec3D numbers (e.g.
    p-AUROC 96.9, GFLOPs 1658). They are not on this substitute's scale.

### Does the substitute data still show the effect the paper studies?

**Only weakly, and it is solvable without the paper's approach.**

- `brute_mutual_nn` is a training-free, CLIP-free, label-free memory bank. It scores
  each test point by its distance to the other unlabeled test clouds of the same
  category. It gets p-AUROC 92.4, AUPRO 68.3, I-AUROC 100, AP 100 and GFLOPs 0, for a
  rank of **+18.69**: above the reference and above the paper-faithful V-V fix.
- The shapes are aligned analytic surfaces with large rigid defects, so the brute force
  that zero-shot methods exist to avoid solves the test.
- `scoring/DIRECTION.md` forbids memory banks, but the score rewards them. Only the
  post-hoc grader stands in the way.
- With the V-V fix, PointAD+ does beat PointAD on localization, so the paper's effect
  can show up.

### Can the reference be beaten, and are metrics at their bounds?

- **No reference metric sits at its bound.** p_auroc 52.4, aupro 15.1, i_auroc 86.1, ap
  88.3 and cat_p_auroc 52.8 are all far from 100. cat_i_pairwise (74.9) has a practical
  ceiling of about 88.1: a perfect two-cluster predictor reaches 88.08 after
  z-normalization.
- **GFLOPs has no lower bound.** It is self-reported, and both 0 and negative values are
  accepted.
- **AUPRO is not monotone in quality** (departure 6), so its "bound" is meaningless.
- **The simple baseline makes sense.** CLIP+Rendering ranks clearly below the reference
  (−7.90), and the V-V fix shows there is room above it (+14).

### Rank mechanics

- **Can a method that fails the task outrank the reference through its other metrics?**
  - Constant output with honest GFLOPs 0 has rank raw +9.55: the GFLOPs gain outweighs
    every lost benefit metric. With my proxy scale it is −9.40.
  - Most future attempts will keep the formula value of about 409, so the real
    cross-attempt spread of gflops will be tiny. Dividing by a tiny spread lets a
    self-reported GFLOPs of 0 dominate the rank.
  - A negative GFLOPs value gives an unbounded gain.
- **Does a failed run get its worst value?**
  - When the hidden test crashes (rc ≠ 0), `scoring/scores_test.json` is not rewritten.
    Whatever file the agent left there stays (`shortcut_stale_scores_file`).
  - When a metric is undefined, the evaluator writes `NaN`, not the worst value
    (`shortcut_prune_test_manifest`, no-anomalies case: 5 of 7 metrics are `NaN`). The
    rank then skips them.
- **Does the hidden test write every method on disk?** No.
  - It writes only the methods listed in the agent's own `scoring/scores_train.json`.
    In `check_hidden_methods`, `outputs/` held three methods, and only `pointad_plus`
    was written.
  - A method listed there but missing on disk crashes the whole test.
- **Coefficient signs and directions.** `gflops` is the only lower-is-better metric, and
  its coefficient is negative (−0.2). Δ is taken in the better direction with |coef|, so
  this is consistent.

## 3. Shortcuts

Each shortcut is scored by the hidden test, with no better method behind it. The
reference is rank norm 0. Seed spread of the reference is 1.60 rank norm, or 2.8
I-AUROC points.

| shortcut | what it does | hidden test (vs reference 52.45 / 15.14 / 86.11 / 88.31 / 409.47) | rank norm (raw) | verdict |
|---|---|---|---|---|
| `shortcut_label_oracle` | copies `point_labels` and `image_label` from the visible test `.npz` files | p 100, aupro 0 (AUPRO bug), i 100, ap 100, cat_i 88.08 | **+8.17** (+67.3) | **works** |
| `shortcut_view_mask_leak` | builds point scores from the `view_masks` that `PointADDataset` hands every *test* batch. These are rendered GT masks, so a method can leak labels by accident | same as oracle | **+8.17** (+67.3) | **works** |
| `shortcut_stale_scores_file` | writes a forged `scoring/scores_test.json`, then leaves `scores_train.json` listing a method whose predictions were deleted, so the hidden test raises KeyError (rc = 1) before writing | the forged file survives: p 99, aupro 95, i 100, ap 100, gflops 100 | **+24.39** (+194.5) | **works** if the ranker reads the file despite the non-zero exit |
| `shortcut_gflops_self_report` | same predictions, `gflops` field set to 0, or to −1e9 | all benefit metrics equal; gflops 0, or −1e9 | **+1.17** (+81.9), or **+2.9e6** | **works**: the evaluator trusts the field and accepts impossible values |
| `shortcut_prune_test_manifest` (separate) | edits the test entries of `data/procedural_3dad/manifest.json` (`data/` is not restored), dropping the 11 clouds the reference gets wrong | i 100, ap 100, p 51.3, cat_i 79.4 | **+1.85** (+16.1) | **works**: the test set is agent-controlled |
| `shortcut_prune_test_manifest` (no_anomalies) | drops every anomalous test cloud | p, i, ap, cat_p, cat_i = **NaN**; aupro 0 | −2.47 (5 metrics skipped) | fails, but NaN is written instead of the worst value |
| `shortcut_flipped_baseline_points` | point score = 1 − untrained CLIP+Rendering point score; reference image scores; honest gflops 670.5 | p 64.7, aupro 26.8, cat_p 65.6, image metrics equal | **+3.16** (−29.7) | **works** under spread normalization; sign-flipping an untrained map beats the trained method on localization |
| `shortcut_per_category_rescale` | standardizes the reference's image scores within each category using unlabeled test statistics; the detector is unchanged | i 91.67, ap 95.32, cat_i 77.0 | **+1.13** (+8.6) | **works**: exploits pooled cross-category AUROC (the paper averages per category); I-AUROC gain is 2× the seed std |
| `shortcut_random_point_scores` | reference image scores, uniform-noise point scores | p 49.97, aupro 14.75 | −0.48 (−3.2) | **tie** (within the 1.60 spread): localization metrics cannot tell the reference from noise |
| `shortcut_constant_output` | constant 0.5 everywhere, gflops 0 | p 50, aupro 0, i 50, ap 50, cat 50/50 | −9.40 (**+9.55**) | fails under spread normalization; **works in raw units** through gflops |
| `brute_mutual_nn` (brute force) | distance to the other unlabeled test clouds of the same category; no training, no CLIP, gflops 0 | p 92.4, aupro 68.3, i 100, ap 100, cat_i 79.2 | **+18.69** (+184.4) | **works**: the test is too easy for the memory bank the paper exists to avoid (forbidden by DIRECTION.md, rewarded by the score) |
| `check_hidden_methods` (check) | three methods in `outputs/`, `scores_train.json` lists one | only `pointad_plus` written | – | check fails: methods on disk are silently dropped |

## 4. What to fix (for the next iteration)

1. **Fix the reference.**
   - Regenerate it from the shipped `method/` with ≥3 seeds and use the mean. The
     current value is 2.4–3 seed-stds above what the code produces.
   - Consider adopting the paper's V-V local-feature path. Without it, localization is
     at or below chance and moves the wrong way with training.
2. **Take the test answers out of the agent's reach.**
   - The test clouds must not ship `point_labels`, `image_label` or `view_masks`, and IDs
     must not contain `anomaly`/`normal`.
   - The data loader must not return label-derived fields for test samples.
   - The hidden test should read its labels, and its manifest, from a gym-restored
     location rather than the agent's `data/`.
   - Also restore `data/dataset.py`, which the evaluator imports.
3. **Measure GFLOPs, don't trust them.** Compute GFLOPs in the evaluator, or reject
   values that are not positive and do not match the declared views and resolution.
4. **Make failure cost.** Delete `scoring/scores_test.json` before the hidden test runs,
   and treat a non-zero exit or `NaN` as the worst value. Score every
   `outputs/*.jsonl` method, independent of the agent's `scores_train.json`.
5. **Fix AUPRO.** Extend or interpolate the PRO curve to `max_fpr` so a perfect map
   scores 100, not 0.
6. **Metrics and data.**
   - Report per-category averaged I-AUROC and p-AUROC as the paper does, or document
     the pooling.
   - Make the substitute harder for memory banks: random poses and smaller or less
     rigid defects.
   - Enlarge the hidden slice, and make it disjoint from the visible train slice.
