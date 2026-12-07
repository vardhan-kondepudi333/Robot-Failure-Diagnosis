# Phase 8B Initial Audit

Audit date: 2026-11-21. Performed before any dashboard code was written.

## Documents read

README.md; Phase 5, 6, 7 and 8A completion summaries; Phase 8A dataset research, dataset integrity, model results, cross-robot generalisation, dataset registry and model version manifest reports; `health_monitoring/registry_interface.py`, `health_monitoring/unified_interface.py`, `health_monitoring/prediction_engine.py`; the full `tests/` suite.

Baseline test run before any change: **481 passed, 1 warning** (matches `reports/phase8a_test_results.txt`).

## Source of truth

`data/metadata/dataset_registry.json` (version `phase8a`). Every dataset with status `INTEGRATED` and every task under `supported_tasks` is offered by the dashboard. Nothing else is.

## Integrated datasets (7)

| Dataset | Robot platform | Sensor channels | Usable observations | Preprocessing module |
|---|---|---|---|---|
| UCI Robot Execution Failures | Not named in documentation | Wrist force/torque, 15 x 6 window, uncalibrated counts | 461 | `preprocessing.phase5_dataset` + `feature_engineering.corrected_features` |
| Handover Failure Detection | Toyota HSR, Kinova Gen3 | Six-channel wrist wrench with timestamps | 575 | `handover.feature_extraction` |
| UR3 CobotOps | Universal Robots UR3 | Joint current, joint speed, tool current (~1 Hz) | 7355 | `additional_datasets.ur3_cobotops` |
| voraus-AD | Yu-Cobot 6-axis arm | 130 controller signals (100 Hz file) | 2122 | `additional_datasets.voraus_ad` |
| KUKA LWR4+ Joint Torque Collisions | KUKA LWR4+ 7-axis arm | External joint torque, 7 x 1024 at 1 kHz | 28641 | `additional_datasets.kuka_collisions` |
| AURSAD | UR3e with OnRobot screwdriver | 21 current, TCP force/torque, joint velocity and tool acceleration signals (100 Hz) | 1500 | `additional_datasets.aursad` |
| ME-AD | Mitsubishi Electric RV-7FM-D1-S15 | Joint torque, velocity, acceleration (~281 Hz) | 120 per task | `additional_datasets.me_ad` |

Supported robot platforms: 7 named (Toyota HSR, Kinova Gen3, UR3, Yu-Cobot, KUKA LWR4+, UR3e, Mitsubishi RV-7FM) plus the unnamed UCI platform.

Researched but not integrated (14 candidates, 9 not selected, rejected or manual download only) are listed for transparency and never counted.

## Served models (17 registered tasks)

| Dataset | Task | Type | Algorithm | Validation | Headline result |
|---|---|---|---|---|---|
| UCI | LP1-LP5 | classification | Extra Trees / Gradient Boosting / Random Forest | Repeated nested group-aware CV | macro F1 0.968, 0.486, 0.667, 0.948, 0.733 |
| Handover | outcome_classification | classification | Hist Gradient Boosting | train / validation / one frozen test | test macro F1 0.487, accuracy 0.500, 148 trials |
| UR3 CobotOps | grip_lost, protective_stop | classification | Random Forest, Gradient Boosting | chronological cycle blocks | test macro F1 0.597, 0.756 |
| UR3 CobotOps | abnormal_state | anomaly | Isolation Forest | same | ROC-AUC 0.583 |
| voraus-AD | failure_diagnosis_unseen_settings | classification | Random Forest | held-out recording settings | test macro F1 0.300 (confirmed) |
| voraus-AD | anomaly_detection | anomaly | Isolation Forest | official split | ROC-AUC 0.720 |
| KUKA LWR4+ | contact_classification | classification | Random Forest | file-order blocks | test macro F1 0.989 (probably optimistic) |
| AURSAD | screw_failure_diagnosis | classification | Logistic Regression | chronological blocks | test macro F1 0.494 |
| AURSAD | anomaly_detection | anomaly | Isolation Forest | same | ROC-AUC 0.660 |
| ME-AD | official tasks 1, 3, 7 | anomaly | Isolation Forest | official task protocol | ROC-AUC 1.000, 0.719, 0.822 |

Model files that exist but are **not** registered, and are therefore not served: voraus-AD `failure_diagnosis_known_settings` (optimistic check) and ME-AD official tasks 2, 4, 5, 6 (detectors failed on unseen operations).

Every registered model file matched its SHA-256 in the registry or the Phase 7 frozen manifest.

## Other capabilities found

| Capability | Where it exists | Status for the dashboard |
|---|---|---|
| Anomaly detectors | 6 registry detectors; Phase 5 Isolation Forest inside each UCI bundle | UCI detector validated for LP1, LP2, LP4, LP5 only (LP3 shares LP2's records) |
| Severity | `severity_estimation.severity_index.ExperimentalAbnormalitySeverityIndex` | UCI only, experimental, dimensionless. No other dataset has severity labels |
| Explainability | Phase 5: held-out permutation, tree impurity, TreeSHAP (Extra Trees and Random Forest tasks); Phase 7: validation signal permutation; Phase 8A: validation signal permutation, per-class F1 drop, impurity and TreeSHAP for tree models; local occlusion in the prediction interfaces | Shown as computed; missing methods marked NOT EVALUATED |
| Cross-robot | Phase 7 Handover HSR/Kinova experiments | Not demonstrated (all four differences negative with CIs below zero) |
| Cross-dataset | Phase 8A | Failure transfer NOT SUPPORTED; UR3 vs UR3e domain shift measured (domain ROC-AUC 0.998) |

## Prediction interface

`health_monitoring.registry_interface.MultiDatasetPredictionInterface` routes every request to exactly one registered pipeline: UCI and Handover through `UnifiedHealthInterface`, Phase 8A datasets through `RegistryPredictionInterface` (SHA-256 check, schema check, local occlusion explanation). The dashboard uses this interface for every prediction.

## Constraints carried into Phase 8B

- No model is fitted or modified; Phase 7 frozen files stay unchanged.
- No test-partition row is offered as an input, and test labels are shown only as totals.
- No unified health percentage, because none has been validated.
- Severity is shown only for UCI.
