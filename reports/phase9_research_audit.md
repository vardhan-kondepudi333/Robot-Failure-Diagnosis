# Phase 9 Research Audit

Audit date: 2026-11-21. Evidence base: the project's own reports and result files. Nothing was retrained, re-scored or edited for this audit.

## 1. Sources read

| Area | Files |
|---|---|
| Project status | `README.md`; Phase 5, 6, 7, 8A and 8B completion summaries |
| Datasets | `phase1_dataset_audit.md`, `data_quality_report.md`, `phase8a_dataset_research.md`, `phase8a_dataset_integrity.md`, `phase8a_dataset_registry.md`, `data/metadata/dataset_registry.json` |
| Models and results | `independent_validation_results.md`, `final_model_selection.md`, `phase7_handover_model_results.md`, `phase8a_model_results.md`, `phase8a_me_ad_evaluation.md`, `phase5_artifacts/`, `phase7_artifacts/`, `phase8a_artifacts/` |
| Cross-robot and cross-dataset | `phase7_cross_robot_results.md`, `phase8a_cross_robot_generalisation.md`, `phase8a_cross_dataset_evaluation.md` |
| Leakage | `leakage_audit.md`, `data_leakage_report.md`, `phase8a_leakage_audit.md` |
| Severity | `severity_reanalysis.md`, `severity_estimation_feasibility.md`, `phase8a_severity_feasibility.md` |
| Explainability | `explainability_report.md`, `phase8a_explainability.md`, `phase5_artifacts/explainability/` |
| Features | `feature_formula_audit.md`, `phase8a_feature_engineering.md` |
| Dashboard | `phase8b_dashboard_architecture.md`, `phase8b_testing_results.md` |
| Manifests | `data/metadata/model_manifest.json`, `models/saved/phase7/frozen_manifest.json` |
| Early claims | `novelty_assessment.md` (Phase 1) |

## 2. What has actually been implemented

| Component | Evidence |
|---|---|
| Seven dataset-specific pipelines (UCI, Handover, UR3 CobotOps, voraus-AD, KUKA LWR4+, AURSAD, ME-AD) | `preprocessing/`, `handover/`, `additional_datasets/`; registry status INTEGRATED |
| Integrity and leakage audits (duplicates, overlap groups, conflicting labels, partition checks) | `leakage_audit.md`, `phase8a_leakage_audit.md` |
| Supervised classifiers for 11 tasks | registry `supported_tasks`; SHA-256 recorded |
| Isolation Forest detectors: 6 registry tasks + 4 UCI tasks | registry; `validated_anomaly_results.csv` |
| Experimental Abnormality Severity Index (UCI only) | `severity_estimation/severity_index.py`; `severity_reanalysis.md` |
| Permutation, impurity, TreeSHAP and occlusion explanations | explainability artifacts |
| Unified multi-dataset prediction interface | `health_monitoring/registry_interface.py` |
| Streamlit dashboard, 12 pages | `dashboard/`; 577 tests passing (`phase8b_test_output.txt`) |

## 3. What has been experimentally validated

| Result | Validation design | Value |
|---|---|---|
| UCI LP1-LP5 classification | Repeated nested group-aware CV (overlap groups) | macro F1 0.968, 0.486, 0.667, 0.948, 0.733 |
| UCI anomaly detection (LP1, LP2, LP4, LP5) | Out-of-fold, threshold fixed in advance | ROC-AUC 0.984-1.000; FPR 0.038-0.080 |
| Handover outcome classification | Train / validation / single frozen test (148 trials) | macro F1 0.487 (95% CI 0.402-0.565), accuracy 0.500 |
| Handover cross-robot transfer | Per-robot source models, target test sets | all four differences negative, CIs below zero |
| UR3 grip loss / protective stop | Chronological cycle blocks, single test | macro F1 0.597 / 0.756 |
| voraus-AD diagnosis, unseen recording settings | Whole settings held out per class | macro F1 0.300 (95% CI 0.119-0.337) |
| KUKA contact classification | File-order 50-window blocks | macro F1 0.989 (probably optimistic) |
| AURSAD screw diagnosis | Deduplicated, chronological blocks | macro F1 0.494 |
| Phase 8A anomaly detection | Normal-only training, q95 validation threshold | ROC-AUC 0.583 (UR3), 0.720 (voraus), 0.660 (AURSAD), 1.000 / 0.719 / 0.822 (ME-AD tasks 1, 3, 7) |
| Reproducibility | Saved models re-scored | 16 of 16 Phase 8A results reproduced exactly |

## 4. What remains experimental

- **Severity index (UCI):** dimensionless, built from uncalibrated counts with constants that have no documented derivation; medians increase across LP3 position classes but means do not (bootstrap probability 0.427).
- **Explanations:** describe model dependence on validation or held-out folds; they are not causal and correlated features share importance.
- **KUKA result:** no session identifiers, so session leakage cannot be excluded.
- **ME-AD:** task 1 separation also appears on joints unrelated to the induced fault; healthy cycles always precede faulty ones.
- **Dashboard:** verified with automated tests and a live headless-browser run on Linux; not yet run on the project's Windows machine.

## 5. What is unsupported

| Capability | Why |
|---|---|
| Future-failure prediction / prognosis | UCI windows are recorded after failure detection; Handover, voraus-AD, KUKA and AURSAD are completed episodes; UR3 labels are concurrent state flags |
| Remaining useful life | No run-to-failure labels; ME-AD has a progressive fault but no RUL ground truth |
| Physical severity / damage | No calibration, no damage labels |
| Cross-dataset failure transfer | No two datasets share a robot and a failure definition |
| Cross-robot generalisation | Tested on Handover only; not demonstrated |
| Unified health score | Never defined or validated; deliberately not produced |
| Real-time or live-robot monitoring | No hardware integration |

## 6. What cannot be claimed scientifically

1. **A new algorithm.** All models are standard (Random Forest, Extra Trees, Gradient Boosting, Histogram Gradient Boosting, Logistic Regression, Isolation Forest, One-Class SVM, Mahalanobis distance).
2. **"Failure prognosis"** in the project title, unless redefined as diagnosis of recorded executions. The title term is not supported by the data.
3. **Several Phase 1 statements in `novelty_assessment.md`.** That document predates the experiments. It describes a "multi-stage cascaded" pipeline, a "hardware-agnostic sensor abstraction layer", "physics-grounded" attribution, a "Physical Severity Index" calibrated against LP3, and "pioneering" an architecture. The implemented system has none of the cascade or abstraction layer. The severity index was renamed experimental after reanalysis. No calibration exists. Those statements are superseded and must not be reused.
4. **Cross-dataset or cross-robot generalisation.** Results show the opposite.
5. **That one algorithm is superior.** Selection varied across outer folds (`final_model_selection.md`), and dataset scores are not comparable.
6. **Field or deployment performance.** All results are offline on public recordings.
7. **voraus-AD known-settings score (0.975) as performance.** Only 0.300 may be quoted.
8. **Validation scores as estimates of generalisation.** They selected the models.

## 7. Discrepancies found during the audit

| Item | Finding | Handling |
|---|---|---|
| README badge "Phase 1 Completed" and text saying the Handover training archive is absent | Out of date (Phase 7 used it) | Recorded; README section for Phase 9 points to current reports |
| Feature names in early reports (`F_kinetic_energy`, `peak_impact_magnitude`) | Renamed in the formula audit because they implied calibrated physics | Phase 9 documents use corrected names only |
| Original UCI selection scores (e.g. LP3 0.742) | Optimistic; replaced by nested estimates | Phase 9 quotes nested results only |
| AURSAD preliminary 0.538 | Computed before duplicates were removed; discarded | Phase 9 quotes 0.494 |
| voraus-AD preliminary 0.975 | Repeated recording settings | Phase 9 quotes 0.300 |
| Severity "physical" naming | Withdrawn in reanalysis | Phase 9 uses "Experimental Abnormality Severity Index" |

## 8. Conclusion

The project is a rigorous **comparative, leakage-aware evaluation of standard ML methods for diagnosing and detecting failures in recorded robot executions across seven heterogeneous public datasets**, delivered through a dataset-specific unified prediction interface and dashboard. Its scientific value lies in the evaluation design and the honestly reported negative findings, not in algorithmic novelty or prognosis.
