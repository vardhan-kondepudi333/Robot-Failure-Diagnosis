# Phase 10E: Final Results Verification

Date: 2026-11-21. Method: `reports/phase10_tools/verify_results.py` (read-only) reads each value directly from the saved source file and compares it, after rounding to three decimals, with the value stated in the Phase 9 documents (`reports/phase9_consolidated_results.csv` and `reports/phase9_research_paper.md`). No model was loaded or retrained and no result file was changed. Raw script output: `reports/phase10_tools/verify_results_output.md`.

**Outcome: 21 of 21 checks MATCH. No discrepancy was found, so nothing was corrected.**

## Verification table

| Metric | Phase 9 value | Source value | Source file | Status | Note |
|---|---|---|---|---|---|
| Handover test macro F1 | 0.487 | 0.4870 | phase7_artifacts/test_metrics.csv | MATCH |  |
| Handover test accuracy | 0.500 | 0.5000 | phase7_artifacts/test_metrics.csv | MATCH |  |
| Handover usable test trials | 148 | 148 | phase7_artifacts/test_metrics.csv | MATCH | 151 labelled; 3 flat recordings excluded (phase7_completion_summary.md) |
| voraus-AD repeated-settings macro F1 (optimistic, not served) | 0.975 | 0.9747 | phase8a_artifacts/model_results.csv | MATCH |  |
| voraus-AD unseen-settings macro F1 | 0.300 | 0.3004 | phase8a_artifacts/model_results.csv | MATCH |  |
| Cross-robot cross_HSR_to_Kinova_no_adaptation (macro F1 difference) | -0.395 | -0.3952 (CI -0.526 to -0.259) | phase7_artifacts/cross_robot_differences.csv | MATCH |  |
| Cross-robot cross_HSR_to_Kinova_target_normalised (macro F1 difference) | -0.399 | -0.3986 (CI -0.520 to -0.254) | phase7_artifacts/cross_robot_differences.csv | MATCH |  |
| Cross-robot cross_Kinova_to_HSR_no_adaptation (macro F1 difference) | -0.241 | -0.2408 (CI -0.348 to -0.131) | phase7_artifacts/cross_robot_differences.csv | MATCH |  |
| Cross-robot cross_Kinova_to_HSR_target_normalised (macro F1 difference) | -0.147 | -0.1472 (CI -0.263 to -0.030) | phase7_artifacts/cross_robot_differences.csv | MATCH |  |
| Cross-robot generalisation demonstrated? | No | No (all four CIs below zero) | phase7_cross_robot_results.md | MATCH |  |
| Macro F1 range (served classifiers) | 0.300 to 0.989 | 0.3004 to 0.9889 | phase9_consolidated_results.csv <- model_results.csv, nested_cv_summary.csv, test_metrics.csv | MATCH |  |
| AURSAD recordings in exact duplicate pairs | 964 | 964 | data/processed/additional_dataset_04/audit.json | MATCH | 60 conflicting pairs; 2042 -> 1500 |
| ME-AD official_task_1 Isolation Forest ROC-AUC / recall | 1.000 / 1.000 | 1.0000 / 1.0000 | phase8a_artifacts/anomaly_results.csv | MATCH | seen operations, served |
| ME-AD official_task_3 Isolation Forest ROC-AUC / recall | 0.719 / 0.020 | 0.7195 / 0.0200 | phase8a_artifacts/anomaly_results.csv | MATCH | seen operations, served |
| ME-AD official_task_7 Isolation Forest ROC-AUC / recall | 0.822 / 0.220 | 0.8220 / 0.2200 | phase8a_artifacts/anomaly_results.csv | MATCH | seen operations, served |
| ME-AD official_task_2 Isolation Forest ROC-AUC / recall | 0.067 / 1.000 | 0.0670 / 1.0000 | phase8a_artifacts/anomaly_results.csv | MATCH | unseen operations, not served |
| ME-AD official_task_4 Isolation Forest ROC-AUC / recall | 0.612 / 0.920 | 0.6120 / 0.9200 | phase8a_artifacts/anomaly_results.csv | MATCH | unseen operations, not served |
| ME-AD official_task_5 Isolation Forest ROC-AUC / recall | 0.433 / 1.000 | 0.4330 / 1.0000 | phase8a_artifacts/anomaly_results.csv | MATCH | unseen operations, not served |
| ME-AD official_task_6 Isolation Forest ROC-AUC / recall | 0.162 / 1.000 | 0.1615 / 1.0000 | phase8a_artifacts/anomaly_results.csv | MATCH | unseen operations, not served |
| Severity index name and scope | Experimental Abnormality Severity Index; UCI only; not physical damage | renamed "Experimental Abnormality Severity Index"; no calibration against physical damage | severity_reanalysis.md | MATCH |  |
| Paper states no failure prediction | diagnosis, not prognosis | present | phase9_research_paper.md | MATCH |  |


## Notes on each required item

1. **Handover 0.487 / 0.500 / 148.** Matches `phase7_artifacts/test_metrics.csv` (row `main_all_robots`). 151 test trials are labelled; 3 flat recordings were excluded before feature extraction, leaving 148 usable trials. The 95% bootstrap CI for macro F1 is 0.402 to 0.565. This is close to the four-class level of a weak classifier and must be presented as a modest result.
2. **voraus-AD 0.975 vs 0.300.** Both match `phase8a_artifacts/model_results.csv`. 0.975 comes from a split that repeats recording settings between training and test. It is optimistic and is **not** the served model's headline. 0.300 is the honest unseen-settings result. Present 0.300 as the main voraus-AD diagnosis figure.
3. **Cross-robot results are direction-specific.** All four macro F1 differences match `phase7_artifacts/cross_robot_differences.csv`. Every 95% CI lies entirely below zero, so cross-robot generalisation was **not** demonstrated in either direction. HSR→Kinova loses about 0.40; Kinova→HSR loses 0.24 without adaptation and 0.15 with target normalisation. Never quote a single "cross-robot" number.
4. **Severity index.** `severity_reanalysis.md` renames the score to "Experimental Abnormality Severity Index" and states that it is not calibrated against physical damage. It is computed only for the UCI dataset. It must never be described as validated damage or a health score.
5. **Macro F1 range 0.300 to 0.989.** Recomputed from the served classifiers in the consolidated table (held-out test or nested CV results). The minimum is voraus-AD unseen settings (0.3004) and the maximum is KUKA contact classification (0.9889). The optimistic voraus-AD 0.975 is excluded because it is not served.
6. **AURSAD 964 duplicates.** `audit.json` reports 964 recordings that belong to exact-duplicate pairs, with 60 pairs carrying conflicting labels. After removal, 2,042 recordings became 1,500. The reported AURSAD macro F1 (0.494) is the post-deduplication value; the preliminary 0.538 was measured before deduplication and must not be used as the result.
7. **ME-AD task values.** All seven Isolation Forest results match `phase8a_artifacts/anomaly_results.csv`. Only tasks 1, 3 and 7 (operations seen in training) are served. Tasks 2, 4, 5 and 6 (unseen operations) have ROC-AUC 0.067 to 0.612, so the detectors do not transfer to unseen operations. These remain reported failures, not hidden ones.
8. **Claims check.** The research paper states that the work "does not support failure prognosis". It does not claim future-failure prediction, live robot monitoring or cross-robot generalisation.

## Items not re-verified in this step

- UCI nested-CV values (0.968 / 0.486 / 0.667 / 0.948 / 0.733) were verified in the Phase 9 consistency audit (`reports/phase9_consistency_checks.csv`). They were not re-checked here because Phase 10 left `nested_cv_summary.csv` unchanged and the 577-test suite (which includes the Phase 5 report tests) passed.
- UR3 values (0.597, 0.756) and the UR3/UR3e domain AUC (0.998) were also covered by the Phase 9 audit and are **not re-verified in Phase 10**. Status: verified in Phase 9, not repeated.
