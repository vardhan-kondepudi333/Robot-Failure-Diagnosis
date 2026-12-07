# Phase 13: Strengthening the Project (more features, ensembles, robustness, evidence page)

Date: 2026-12-03. Environment: cloud Linux copy (Python 3.13, scikit-learn 1.9.1, 2 CPU cores).
Windows validation of Phase 13 is **NOT TESTED** yet (see the checklist at the end).

## 1. What was asked and what was possible

The request was to make the project stronger, adding more data and more features if needed.

* **More data: not added.** The cloud session can only reach GitHub and PyPI. Zenodo, UCI, Kaggle, figshare,
  Mendeley and Hugging Face were unreachable, and every dataset already on `D:` is already integrated.
  Candidates and a manual procedure are in [docs/DATA_ACQUISITION_GUIDE.md](../docs/DATA_ACQUISITION_GUIDE.md).
  The most suitable candidate found is the TuLAUT cobot anomaly dataset (IEEE Access 2023,
  doi:10.1109/ACCESS.2023.3289068; Zenodo record 5849300). Its licence was not stated on the record page when it was checked.
* **More features and analysis: added.** Three new experiments (H, I, J) were run on the existing data, with a
  second pre-declared family of 16 Holm-corrected tests, two figures, a new dashboard page, 11 tests, paper and slides.
* **Possible licence discrepancy found (not corrected silently):** the registry lists voraus-AD as CC BY-NC-SA 4.0.
  The arXiv listing of the voraus-AD paper shows CC BY-NC-ND 4.0, which may apply to the paper only.
  **UNRESOLVED.** Check the licence file in the dataset download.

## 2. Rules kept

No existing model was retrained or overwritten. No locked result, threshold or parameter was changed. The Phase 12
test family (`reports/phase12_artifacts/hypothesis_tests.csv`, 27 tests, 11 significant) is unchanged. All new outputs are
in `reports/phase13_artifacts/`, `reports/figures/phase13/` and `phase13/`. Edited files were backed up to
`backups/pre_phase13_20261203/`. The new tests check that the frozen Phase 8A model files still match their SHA-256 values.

## 3. Experiment H: new feature families on UCI (RQ6)

**Question.** Do new hand-crafted features from the same 15×6 force/torque windows add information beyond combined_122?

**New families (81 features, uncalibrated counts, no physical units claimed):**
* spectral_30: rFFT band fractions (low, mid, high), spectral centroid, normalised spectral entropy per channel;
* difference_18: max |first difference|, std and mean |second difference| per channel (not a calibrated jerk);
* coupling_15: Pearson correlation between every channel pair;
* shape_18: peak position, crest factor, late-third energy fraction per channel.

**Protocol.** Same outer splits as Phase 5 (5 repeats × 5 group-aware folds, seed 42 + repeat). To isolate the
representation, the classifier is fixed (random forest, 300 trees, balanced; gradient boosting, lr 0.1, depth 3, 200 iterations).
There is no inner tuning or feature selection.

**Results (pooled macro F1, mean of 5 repeats):**

| Task, classifier | base_122 | + spectral | + difference | + coupling | + shape | extended_203 |
|---|---|---|---|---|---|---|
| LP1 RF | 0.963 | 0.968 | 0.963 | 0.968 | 0.968 | 0.968 |
| LP2 RF | 0.498 | 0.543 | 0.454 | 0.499 | 0.555 | 0.498 |
| LP3 RF | 0.654 | 0.662 | 0.690 | 0.649 | 0.658 | 0.695 |
| LP4 RF | 0.928 | 0.939 | 0.928 | 0.926 | 0.930 | 0.930 |
| LP5 RF | 0.769 | 0.742 | 0.766 | 0.756 | 0.767 | 0.742 |
| LP1 HGB | 0.965 | 0.962 | 0.962 | 0.965 | 0.967 | 0.964 |
| LP2 HGB | 0.119 | 0.119 | 0.119 | 0.119 | 0.119 | 0.119 |
| LP3 HGB | 0.149 | 0.149 | 0.149 | 0.149 | 0.149 | 0.149 |
| LP4 HGB | 0.902 | 0.902 | 0.902 | 0.899 | 0.896 | 0.891 |
| LP5 HGB | 0.708 | 0.697 | 0.699 | 0.707 | 0.712 | 0.675 |

**Finding.** Extended_203 vs base_122 was **not significant for any of the 10 task-classifier pairs after Holm**.
The best raw estimate is LP3 RF, +0.041 (95% CI −0.017 to +0.101). LP5 RF is −0.027 (raw p = 0.046, Holm p = 0.64).

**Explained discrepancy.** On LP2 and LP3 (47 records) the fixed gradient-boosting model predicted only the majority class
for every feature set. Its default minimum leaf size of 20 is larger than half of each training fold, so no split is possible.
Those two comparisons are therefore uninformative (estimate exactly 0, p = 1). They were kept in the family as
pre-declared and were not re-tuned after the result was seen. The Phase 5 nested results (tuned, auto-selected) are unaffected.

## 4. Experiment I: soft-voting ensembles (RQ6)

**Protocol.** For each Phase 8A classification task, the three best validation-leaderboard candidates with probability output
(distinct algorithms; SVM_RBF excluded because the Phase 8A SVM has no probability output) were refitted on the training partition with the
Phase 8A settings. Their probabilities were averaged, and the test partition was scored once. Reproduction check:
the served models' validation and test macro F1 match `model_results.csv` exactly (tested).

| Task | Served test | Ensemble test | Difference [95% CI] | Holm p |
|---|---|---|---|---|
| UR3 grip lost | 0.597 | 0.609 | +0.011 [−0.044, +0.065] | 1.00 |
| UR3 protective stop | 0.756 | 0.727 | −0.029 [−0.058, −0.002] | 0.53 |
| voraus-AD known settings | 0.975 | 0.959 | −0.015 [−0.045, +0.007] | 1.00 |
| voraus-AD unseen settings | 0.300 | 0.343 | +0.043 [−0.029, +0.095] | 1.00 |
| KUKA contact | 0.989 | 0.992 | +0.003 [+0.001, +0.006] | 0.15 |
| AURSAD screw | 0.494 | 0.501 | +0.006 [−0.050, +0.062] | 1.00 |

**Finding.** None of the six differences is significant after Holm. The served models stay as they are; the ensembles are research artefacts only.

## 5. Experiment J: robustness stress test (RQ7)

**Protocol.** The frozen served Phase 8A classifiers are used for prediction only, on the test partition.
(a) Gaussian noise on every input feature, σ = level × training-partition std (levels 0.1, 0.25, 0.5, 1.0; 10 seeds).
(b) Loss of one sensor signal: all features derived from it are set to missing, and the pipeline's own imputer fills in the training median.
This is a **simulated** stress test, not a measurement of real sensor faults.

| Task (clean test macro F1) | σ 0.1 | σ 0.25 | σ 0.5 | σ 1.0 | Majority baseline |
|---|---|---|---|---|---|
| KUKA contact (0.989) | 0.988 | 0.965 | 0.848 | 0.656 | 0.221 |
| voraus known settings (0.975) | 0.929 | 0.819 | 0.632 | 0.403 | 0.041 |
| UR3 protective stop (0.756) | 0.574 | 0.517 | 0.496 | 0.486 | 0.485 |
| UR3 grip lost (0.597) | 0.601 | 0.535 | 0.494 | 0.493 | 0.493 |
| AURSAD screw (0.494) | 0.479 | 0.430 | 0.395 | 0.307 | 0.211 |
| voraus unseen settings (0.300) | 0.293 | 0.276 | 0.277 | 0.201 | 0.018 |

Worst single-signal losses: AURSAD `actual_TCP_force_2` −0.272; UR3 protective stop `Current_J2` −0.235;
voraus known settings `supply_voltage_6` −0.163; KUKA `joint7` −0.114; UR3 grip lost `Current_J1` −0.105. The median loss per task is at most 0.014.

**Finding.** At σ = 0.25 most models keep 84–98% of their clean macro F1. The UR3 protective-stop model is fragile: it loses 24%
already at σ = 0.1 and is close to its majority-class baseline at σ = 0.5. Both UR3 models are within 0.011 of their majority-class baseline by σ = 0.5.
Single-signal loss is mostly harmless, but each task has 1–5 signals whose loss costs more than 0.05.

## 6. Dashboard

The new page **Evidence & Model Cards** (Research section; 15 pages in total) has five tabs: an interactive forest plot and table of both hypothesis families,
H, I, J, and a browser for the model and dataset cards with Markdown download. Browser check in the cloud copy:
the page and all five tabs rendered without exceptions (Playwright, Streamlit 1.67). The status line now reads "Phase 13".

## 7. Files

* Code: `phase13/feature_families.py`, `ensembles.py`, `robustness.py`, `hypothesis_tests.py`, `figures.py`, `run_all.py`
* Results: `reports/phase13_artifacts/` (expH_*, expI_*, expJ_*, hypothesis_tests_phase13.csv)
* Figures: `reports/figures/phase13/fig20_feature_families.png`, `fig21_ensembles_robustness.png` (paper copies in `paper/figures/`)
* Dashboard: `dashboard/pages/evidence.py`; `navigation.py` and `config.py` edited
* Tests: `tests/test_phase13.py` (11 tests); `tests/test_phase8b_dashboard.py` page count 14 → 15
* Paper: RQ6–RQ7, contribution C6, Section V-G, Table `tests13`, Figures 20–21; now 8 pages
* Slides: 24 (two new Phase 13 slides; notes renumbered)
* `docs/DATA_ACQUISITION_GUIDE.md`

## 8. Windows checklist for Phase 13 (NOT TESTED)

1. `python -m pytest tests -q`: expected 610 passed (599 + 11). Cloud result for the Phase 8B, 11 and 13 test files: 129 passed.
2. `streamlit run dashboard/app.py`, then open Research → Evidence & Model Cards and click all five tabs.
3. Optional: `python -m phase13.run_all --quick` (estimated 15–20 min) should reproduce the I, J and test CSVs.
4. Rebuild the submission: `python reports/phase10_tools/build_submission.py`.
