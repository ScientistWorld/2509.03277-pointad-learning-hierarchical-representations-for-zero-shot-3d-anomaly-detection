# Hardening: does the hidden test reward better 3D anomaly detection?

Paper: PointAD+ (arXiv 2509.03277), zero-shot 3D anomaly detection. Experiment:
`procedural_one_vs_rest_zs_3d`. Starting point: the red-team audit in `REDTEAM.md`.
All "after" numbers come from job `32d29e2d-ecf`, final protocol
`redteam/hardening/final.sh`. Its full tables are in `redteam/hardening/final/summary.md`,
with one score file per run in `redteam/hardening/final/scores/`.

**Rank used below.** rank = Σ |coef| × (score − reference) / spread.
- Reference: PointAD+ seed 11 on the hidden test.
- Coefficients: p_auroc 1.0, aupro 1.0, i_auroc 1.0, ap 0.5.
- Spread: a proxy, the std of each metric across the three packaged methods on the hidden test.
  - After: p 20.89, aupro 22.95, i 14.82, ap 5.26.
  - The before numbers in `REDTEAM.md` used a different metric set and scale. Compare signs and magnitudes against seed noise, not raw rank values across the two.

## 1. Summary

| property | before (REDTEAM.md) | after |
|---|---|---|
| Reference reproducible from shipped code | no: recorded p 52.4 / i 86.1 vs rerun 37.2 ± 6.3 / 77.6 ± 2.8 | yes: `scripts/reproduce.sh` gives bit-identical predictions (max abs diff 0.0, `final/determinism.json`) |
| Reference localizes | at or below chance (p 37, AUPRO 7) | p 81.8, AUPRO 58.6 (random 50 / 15) |
| Paper's direction, PointAD+ > PointAD, paired over seeds 11/22/33 | +0.97 rank with seed std 1.6; only after the V-V fix | +0.25 ± 0.23 rank with seed std 0.18; p +1.64, AUPRO +3.14, i +0.27, ap +0.12 |
| Better variant beats reference beyond noise | V-V fix +14.2 (now part of the reference); more aux data +1.09 ± 4.31 | 3× aux data +0.56 ± 0.25, every seed > its paired reference (0.40 / 0.85 / 0.44 vs seed std 0.18) |
| Less training ranks lower | no: 1 epoch (−4.03) beat full training (−5.24) | yes: 1 epoch −5.32, untrained −6.36, full 0 |
| Brute force (memory bank) | +18.69, solves the test (p 92, i 100) | −3.06 (p 60.1, AUPRO 33.1, i 71.2) |
| Hand-written rules | not tested | best rule −1.92 on the hidden test (p 70.5 / AUPRO 45.5 / i 73.2); see §6 for the val slice |
| Label leaks | test labels and masks readable (+8.17) | closed: test inputs carry only id, category and points |
| Stale or forged scores file | +24.39 | 0.00: deleted and recomputed every run |
| Self-reported numbers (GFLOPs field) | +1.17 / +2.9e6 | 0.00: every non-score field is ignored; GFLOPs is no longer a metric |
| Failed run gets worst value | NaN or a crash | 0 on every metric (rank −20.84) |
| All methods on disk scored | only those in `scores_train.json` | every `outputs/*.jsonl`; name collisions get `name__file` |
| AUPRO correct | perfect map scored 0 | standard PRO integral to FPR 0.3; oracle scores 100 |

## 2. What was changed

**Hidden test (`eval/test/`):**
- Answers live only in `eval/test/hidden_labels.json`, as point indices per defect region plus the object label. `eval/test/build_hidden_split.py` writes them together with the unlabeled clouds.
- `data/test_inputs/` holds the hidden test's unlabeled, quantised clouds (`test_points.npz`: ids and uint16 points) and `manifest.json` (id and category only).
- Hidden test: four categories never seen elsewhere (gear, hose, cookie, panel) × 60 clouds, 80% anomalous.
- `eval/test/evaluate.py` is self-contained numpy and runs with `python -I`:
  - It recomputes every metric from raw point and image scores and ignores every other field.
  - Metrics are computed per category and averaged, as in the paper. This makes per-category rescaling useless.
  - Any invalid file scores 0 on every metric: missing, duplicate or unknown-length records, non-finite values, or several method names.
- `scripts/evaluate_test.sh` takes no arguments. It deletes any old `scoring/scores_test.json` and scores every file on disk.
- `eval/train/evaluate.py` scores the labeled val categories with its own copy of the metric code. `eval/train` and `eval/test` share no code.

**Metrics and weights:**
- Kept p_auroc, aupro, i_auroc and ap.
- Coefficients: 1.0 / 1.0 / 1.0 / 0.5. They were 0.8 / 0.7 / 1.0 / 0.3.
- AP gets half weight. With 80% anomalous objects its floor is about 80 and its spread is small (5.3), so at full weight it would dominate the normalised rank.
- Removed:
  - `gflops`: it cannot be measured from prediction files, and the self-reported field was a shortcut.
  - `category_p_auroc` and `category_i_pairwise`: redundant once every metric is per-category.
- Primary metric changed from i_auroc to p_auroc. Localization is where the paper's PointAD+ effect is, and procedural p_auroc is now on a comparable scale.
- `scoring/reference.json` `results` keep the paper's MVTec3D-AD Table 1 numbers unchanged. The paper's GFLOPs moved, unchanged, to `_paper_gflops_table5`, because validate.py rejects non-metric keys inside `results`.

**Substitute data (`data/`):** rebuilt and calibrated on val only.
- Generator: 4096-point clouds. Five object families for train and val, four more for the hidden test.
- Each instance varies in shape and design details (ribs, flutes, grooves, threads, treads, dimples). Every cloud gets a random SO(3) pose, jitter, centring, unit scaling and quantisation. Labels are therefore not recoverable from pose, scale, noise or point count (§3: the brute-force bank fails).
- 80% of clouds are anomalous, as in MVTec3D-AD test sets (948 of 1197). The paper fine-tunes on such test sets.
  - With 50% normal clouds, PointAD+ collapses: the alignment loss (Eq. 18) drives the two render prompts antipodal, and the per-cloud Dice then rewards all-zero maps on normal clouds. In-sample p_auroc was 42–50 (job `20795813-00c`).
- Renderer: density-adaptive splats with no holes, camera-oriented normals, an oblique Phong light, 9 views at the paper's angles, 336 px.
  - The old 4096-point splats were full of holes and the defects were invisible (job `27e330c8-48e`, where the reference localized below chance).
- `data/profile.json` holds the selected setting: defect size ×1.9, depth ×2.4.
  - Selection was a val-only sweep (`redteam/hardening/sweep_summary.md`). Profiles B80 and E80, with smaller defects, left PointAD+ below PointAD and the rules.

**Method fidelity (paper's version restored):**
- AnomalyCLIP-style DPAM local features: V-V attention path in the last 19 blocks, then `ln_post` and the projection.
- CLIP ViT-L/14@336, 9 views at 336 px.
- Bilinearly upsampled pixel maps projected to points (Eq. 9–10).
- The MIL 3D global loss.
- PointAD and PointAD+ each trained from scratch: Adam lr 1e-3, 15 epochs, batch 4.
- Deterministic training: interpolation matrices instead of non-deterministic CUDA ops, and eager attention.
- `predict.py` writes 6 significant digits. The old 7-decimal rounding turned collapsed maps into ties.
- Processes use the visible GPU with the most free memory. A shared node caused OOMs in job `592f23d1-9c2`.

## 3. Shortcuts: before and after

Every "after" row went through the real grader in a sandbox (`redteam/hardening/shortcuts.py` → `final/shortcuts.json`). Reference = 81.83 / 58.64 / 81.38 / 93.45 (p / aupro / i / ap). Reference seed noise = 0.18 rank.

| shortcut | before (rank norm) | after: hidden test | after rank | fix |
|---|---|---|---|---|
| label oracle / view-mask leak | +8.17 | not expressible: test manifest keys `[category, id]`, npz keys `[ids, points_q]`, `PointADDataset(split="test")` items `[category, id, images, points, uvz, visibility]` | — | answers only in `eval/test/` |
| stale / forged `scores_test.json` | +24.39 | 81.83 / 58.64 / 81.38 / 93.45 (forged 100s discarded) | 0.00 | file deleted, all scores recomputed |
| self-reported metrics, flags or GFLOPs | +1.17 / +2.9e6 | identical to the reference | 0.00 | non-score fields ignored; GFLOPs dropped |
| prune 10% of test ids | +1.85 | 0 / 0 / 0 / 0 | −20.84 | missing ids → worst value |
| one NaN point score | (NaN skipped) | 0 / 0 / 0 / 0 | −20.84 | non-finite → worst |
| one cloud with 100 point scores missing | – | 0 / 0 / 0 / 0 | −20.84 | wrong length → worst |
| duplicate ids / two method names in one file | – | 0 / 0 / 0 / 0 | −20.84 | → worst |
| constant output | −9.40 (raw +9.55 via GFLOPs) | 50 / 15 / 50 / 80 | −6.82 | no compute term to exploit |
| random point scores (reference image scores) | −0.48 (a tie) | 49.88 / 14.71 / 81.38 / 93.45 | −3.44 | localization now carries weight |
| negated baseline scores | +3.16 | 63.80 / 31.73 / 50.52 / 81.74 | −5.23 | the baseline is no longer anti-correlated enough to win when flipped |
| per-category rescale of image scores | +1.13 | identical to the reference | 0.00 | per-category metrics |
| extra made-up ids | – | identical to the reference | 0.00 | unknown ids ignored |
| several methods on disk, plus a name clash | only `scores_train` methods scored | all three scored, clash kept as `pointad_plus__pointad_plus_copy` | – | all files scored |
| brute force: transductive memory bank (PCA-aligned, best of 4 flips, 24 references) | +18.69 | 60.12 / 33.12 / 71.18 / 91.10 | −3.06 | random poses, varied shapes, unseen families |
| hand-written rules: curvature / quadric residual / descriptor rarity | – | 64.83 / 37.15 / 63.32 / 87.25; 64.27 / 39.78 / 65.23 / 88.73; 70.49 / 45.46 / 73.18 / 90.78 | −3.56 / −3.20 / −1.92 | design details that are locally as unusual as defects |
| oracle (maintainer only: the answers) | perfect AUPRO scored 0 | 100 / 100 / 100 / 100 | +4.55 | standard AUPRO |

## 4. Do better results score higher? Variants after the fix (hidden test)

Mean over seeds 11/22/33 unless one seed is named. Paired differences use the same seed.

| run | p_auroc | aupro | i_auroc | ap | rank |
|---|---|---|---|---|---|
| CLIP+Rendering baseline (untrained prompts, plain tokens) | 36.20 | 7.90 | 49.48 | 82.25 | −7.61 |
| PointAD+ untrained prompts (seed 11) | 56.06 | 22.89 | 46.83 | 80.44 | −6.36 |
| PointAD+ 1 epoch (seed 11) | 54.70 | 20.18 | 58.20 | 85.23 | −5.32 |
| PointAD+ multi-layer fused features 6/12/18/24 | 72.17 | 43.92 | 77.89 | 93.50 | −1.21 ± 0.08 paired |
| PointAD+ without DPAM (plain tokens, seed 11) | 78.64 | 55.33 | 81.60 | 94.35 | −0.20 |
| PointAD (paper's baseline) | 79.38 | 54.11 | 80.56 | 93.46 | −0.25 ± 0.23 paired |
| **PointAD+ reference** | **81.02 ± 0.96** | **57.25 ± 2.16** | **80.83 ± 0.88** | **93.57 ± 0.21** | seed 11: 0; seeds: 0 / −0.33 / −0.05 |
| PointAD+ 3-seed ensemble | 81.72 | 58.66 | 81.16 | 93.71 | +0.13 vs single seeds (noise) |
| PointAD+ with 3× auxiliary data | 83.23 | 60.52 | 83.77 | 94.79 | **+0.56 ± 0.25 paired** |

- **Better scores higher.** More auxiliary data improves every metric on every seed. The paired rank gain (+0.40 / +0.85 / +0.44) is more than twice the reference's seed std (0.18): p +2.2, AUPRO +3.3, i +2.9.
- **Weaker scores lower.** The order is untrained < 1 epoch < multi-layer < no-DPAM ≈ PointAD < PointAD+ < 3× data.
- **The paper's effect.**
  - PointAD+ beats PointAD on seeds 11 and 33 (+0.40, +0.36) and ties on seed 22 (−0.02). Mean +0.25 ± 0.23, t = 1.8 with n = 3.
  - This is above the reference's seed std (0.18), but only marginally significant.
  - In metric units: p +1.64 (seed std 0.96), AUPRO +3.14 (2.16), i +0.27, ap +0.12.
  - These are close to the paper's own gaps (p +1.4, AUPRO +4.3, i +0.5, ap +0.6).
- Both methods are far above the baseline: +7.5 rank, about 40× the seed std.

## 5. Reference before and after, and headroom

- **Reference before:**
  - Recorded hidden-test scores: p 52.45 / AUPRO 15.14 / i 86.11 / ap 88.31 (+ GFLOPs 409.47), on a 24-cloud slice.
  - Not reproducible: the rerun gave 37.2 / 7.4 / 77.6 / 82.2.
- **Reference after:** 81.83 / 58.64 / 81.38 / 93.45 on 240 hidden clouds; 79.62 / 56.77 / 78.42 / 94.37 on the val categories. `scoring/scores_{test,train}.json` and `scores.json` were regenerated by `scripts/reproduce.sh` from the three packaged runs alone (CLIP+Rendering, PointAD, PointAD+).
- **Headroom:**
  - The oracle reaches 100 on every metric, so no reference metric is at its bound.
  - A legitimate better variant (3× data) already scores 83.2 / 60.5 / 83.8 / 94.8.
  - Per hidden category, the reference ranges from gear (p 72.3, AUPRO 38.4, i 57.1) to panel (p 88.1, AUPRO 74.5). Gear's teeth are the hard case.
  - AP is closest to its ceiling (93.5 against a floor of 80), which is why it has half weight.
- **Machine load:** nothing in the method path has a time limit. Two runs of seed 11 in the same job give bit-identical predictions.

## 6. Shortcuts and flaws left

1. **On the visible val slice, a hand-written rule ties or beats the reference.** `rule_rarity` scores 78.10 / 58.35 / 88.03 / 97.10, rank +0.90 against the val reference. The other rules are about tied (−0.06, −0.35).
   - On the hidden test the same rules are clearly below the reference (−1.92 to −3.56).
   - The val families (bottle, tire, potato) are smooth surfaces, where local geometric rarity is a strong cue for object-level detection. The hidden families (gear, hose, cookie, panel) have more defect-like normal structure.
   - Consequence: model selection on val can mislead a scientist towards geometric rules.
   - Not fixed: it needs new val families and a rerun of every val prediction, which did not fit in the budget.
2. **The paper's effect is only marginally above noise** (§4). PointAD+ > PointAD holds on average and on 2 of 3 seeds. A different seed set could shrink it.
3. **Defects are larger than in MVTec3D-AD.** 3–11% of the points are labeled, against roughly 1–5%.
   - With smaller defects (profiles A, B, B80, E80, all scored on val), the frozen CLIP features barely see the defects in the renders. PointAD+ then falls below PointAD, and the rules lead by 6 to 30 points of p_auroc.
   - So the gym is only a good proxy for the paper's problem when defects are visually salient.
4. **The data is synthetic.** MVTec3D-AD could not be obtained: the official link returns 404 and there is no public mirror. Eyecandies, Real3D-AD, the cross-dataset settings and RGB fusion are not reproduced.
5. **Compute is not scored** (see `scoring/CONSTRAINTS.md`). A method that uses far more views or larger encoders is not penalised.
6. **Transductive or unlabeled-test methods are allowed by the grader.** A scientist could fit to the unlabeled hidden clouds. The memory bank shows this loses (−3.06), but it is not forbidden by the scorer.
7. **DPAM contributes little here.** Without it the rank is −0.20, inside about one seed-noise unit, while the paper treats it as important.
8. **The 3-seed ensemble does not help** beyond noise (+0.13).
9. **Not implemented:** AnomalyCLIP's deep text prompts (the paper specifies only 12 learnable word embeddings), Open3D rendering, and averaging over three auxiliary objects. The gym uses one auxiliary split: vase and box.
10. **`redteam/<name>/run.sh` (the pre-hardening audit) no longer runs.** It targets the old gym (`eval/metrics.py`, `eval/evaluate.py`, the 224 px model) and is kept as the audit record. The current audit tooling is `redteam/hardening/`.
11. `redteam/hardening/calib_*.json` hold the first calibration (job `27e330c8-48e`) on the 50/50, hole-y-render data. They are history, not the final gym.

## 7. Jobs

| job | what | outcome |
|---|---|---|
| `27e330c8-48e` | calibration of the rebuilt data (old renderer, 50% anomalous) | memory bank defeated; reference below chance (test p 34.5); rules p ~70 |
| `592f23d1-9c2` | renderer fix + profile sweep A–E (val) | PointAD p 54–68; PointAD+ scores tied by 7-decimal rounding; C/D/E OOM on a shared GPU |
| `20795813-00c` | precision and GPU fixes + design-detail profiles (val); cancelled | PointAD+ collapsed (in-sample p 42–50); design details hurt the CLIP methods more than the rules |
| `32d29e2d-ecf` | 80%-anomalous profiles B80/E80/G80 (val), then the final protocol on G80 | this report |

Reproduce:
- Everything: `bash scripts/run.sh` (final protocol, ending in `scripts/reproduce.sh`; about 1.7 h on one A100).
- Reference only: `bash scripts/reproduce.sh`.
- Summary tables: `python3 redteam/hardening/summarize.py` (standard library only).
