# Phase 5 Project Audit

## Project status before Phase 5

| Component | Status found | Status after Phase 5 |
|---|---|---|
| UCI loading and cleaning | Working | Retained |
| Feature extraction | Working, with one formula defect and misleading names | Corrected |
| Baseline training | Working, with selection bias | Replaced by nested evaluation |
| Nested evaluation script | Present but with no saved results | Rewritten and executed |
| Anomaly detection | Results reproduced, thresholds not validated | Re-validated |
| Severity index | Unsupported monotonic claim | Reanalysed and renamed |
| Explainability | LP1 and LP4 only | Extended to all five tasks |
| Prediction engine | Missing | Implemented |
| Handover training | Blocked by missing data | Still blocked and documented |

## Findings

| ID | Severity | Location | Finding | Resolution |
|---|---|---|---|---|
| A1 | High | `models/model_training.py` | The best configuration was chosen with the same folds used for reported performance. | Repeated nested cross-validation added. |
| A2 | High | `preprocessing/data_cleaner.py` | Exact-hash groups missed time-shifted and row-reordered records. | Overlap-aware groups added in `preprocessing/grouping.py`. |
| A3 | High | `severity_estimation/evaluate_severity.py` | Hard-coded text claimed monotonic scaling and contradicted the generated table. | Claim withdrawn and statistics recalculated. |
| A4 | High | `reports/overnight_execution_summary.md` | One-Class SVM was described as effective although its false positive rate was 66% to 91%. | Corrected notice added and thresholds re-validated. |
| A5 | Medium | `feature_engineering/time_series_features.py` | Zero crossings counted zero to non-zero transitions. | Formula fixed and regression test added. |
| A6 | Medium | `feature_engineering/physics_features.py` | Names implied kinetic energy and impulse without calibration. | Features renamed. |
| A7 | Medium | `feature_engineering/physics_features.py` | Two ratios were numerically unstable. | Replaced by bounded fractions. |
| A8 | Medium | `evaluation/nested_cross_validation.py` | The earlier script had no tuning, allowed the dummy model as a candidate and silently skipped errors. | Rewritten. |
| A9 | Medium | `models/model_training.py` | The report text claimed engineered features always beat raw features, while the LP5 winner used raw features. | Claim not carried forward. |
| A10 | Medium | `severity_estimation/severity_index.py` | Constants and tiers had no documented basis. | Task-relative reporting adopted. |
| A11 | Low | `reports/handover_preprocessing_readiness.md` | Two sample trials were described as enabling external validation. | Superseded by `reports/handover_dataset_readiness.md`. |
| A12 | Low | `tests/` | The 12 original tests did not cover leakage in depth, formulas or thresholds. | Test suite expanded. |

Original reports, models and processed features are preserved. A full pre-change copy is in `backups/pre_phase5_20261118/`.
