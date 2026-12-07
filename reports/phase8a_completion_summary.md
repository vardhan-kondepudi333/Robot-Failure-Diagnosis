# Phase 8A Completion Summary

| Work item | Status |
|---|---|
| Existing project audit and backup | COMPLETED |
| Dataset research (14 candidates) | COMPLETED |
| Datasets downloaded and integrated | COMPLETED: 5 |
| Dataset-specific pipelines | COMPLETED |
| Model training and evaluation | COMPLETED |
| Cross-dataset failure transfer | NOT SUPPORTED |
| Cross-robot generalisation | NOT DEMONSTRATED |
| Sensor-domain shift analysis | COMPLETED for UR3 and UR3e |
| Dataset registry | COMPLETED |
| Automated tests | COMPLETED: 481 passed, 1 warning |
| Phase 7 frozen files unchanged | 29 of 29 verified |
| Raw file checksums | 56 of 56 files VERIFIED |
| Independent reproduction of reported scores | 16 of 16 results reproduced from saved models |
| Leakage audit | COMPLETED |
| Severity estimation | NOT SUPPORTED by any additional dataset |
| Explainability | COMPLETED on validation data |
| Dashboard | NOT STARTED, as instructed |

## Classification results

| Dataset | Task | Model | Test macro F1 | 95% CI |
|---|---|---|---|---|
| UR3 CobotOps | grip_lost | Random_Forest | 0.597 | 0.513 to 0.688 |
| UR3 CobotOps | protective_stop | Gradient_Boosting | 0.756 | 0.711 to 0.802 |
| voraus-AD | failure_diagnosis_unseen_settings | Random_Forest | 0.300 | 0.119 to 0.337 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | Random_Forest | 0.989 | 0.984 to 0.993 |
| AURSAD | screw_failure_diagnosis | Logistic_Regression | 0.494 | 0.376 to 0.553 |

## Anomaly detection with the saved Isolation Forest

| Dataset | Task | Precision | Recall | False-positive rate | ROC-AUC |
|---|---|---|---|---|---|
| UR3 CobotOps | abnormal_state | 0.109 | 0.106 | 0.080 | 0.583 |
| voraus-AD | anomaly_detection | 0.781 | 0.674 | 0.341 | 0.720 |
| AURSAD | anomaly_detection | 0.364 | 0.049 | 0.032 | 0.660 |
| ME-AD | official_task_1 | 0.862 | 1.000 | 0.200 | 1.000 |
| ME-AD | official_task_2 | 0.556 | 1.000 | 1.000 | 0.067 |
| ME-AD | official_task_3 | 0.333 | 0.020 | 0.050 | 0.719 |
| ME-AD | official_task_4 | 0.575 | 0.920 | 0.850 | 0.612 |
| ME-AD | official_task_5 | 0.556 | 1.000 | 1.000 | 0.433 |
| ME-AD | official_task_6 | 0.556 | 1.000 | 1.000 | 0.162 |
| ME-AD | official_task_7 | 1.000 | 0.220 | 0.000 | 0.822 |

## Main scientific findings

1. **voraus-AD:** diagnosis looks excellent when recording settings repeat, but falls sharply on unseen settings. Only the unseen-settings result should be quoted.
2. **AURSAD:** the source contains 964 recordings in exact duplicate pairs, and 60 pairs have conflicting labels. These were removed before modelling.
3. **KUKA LWR4+:** the very high score is probably optimistic, because no session identifiers exist.
4. **UR3 CobotOps:** unsupervised detectors perform poorly, while supervised event detection is moderate.
5. **ME-AD:** in-distribution scores are high, but joints unrelated to the fault separate the cycles equally well, and detectors fail on unseen operations. See `reports/phase8a_me_ad_evaluation.md`.
6. **Cross-dataset:** no valid failure-transfer experiment exists among these datasets.

## All candidates

| Dataset | Priority | Decision |
|---|---|---|
| voraus-AD | HIGH PRIORITY | SELECTED |
| AURSAD | HIGH PRIORITY | SELECTED |
| Robot Joint Torque Measurements for Accidental Collisions and Intentional Contacts | HIGH PRIORITY | SELECTED |
| UR3 CobotOps | HIGH PRIORITY | SELECTED |
| ME-AD: Progressive Robotics Anomaly Detection Dataset | HIGH PRIORITY | SELECTED |
| Physical Human-Robot Contact Detection | MEDIUM PRIORITY | MANUAL DOWNLOAD |
| RoAD: Robotic Arm Dataset | MEDIUM PRIORITY | MANUAL DOWNLOAD |
| IMAD-DS (RoboticArm subset) | MEDIUM PRIORITY | NOT SELECTED |
| REASSEMBLE | MEDIUM PRIORITY | NOT SELECTED |
| Degradation Measurement of Robot Arm Position Accuracy | LOW PRIORITY | NOT SELECTED |
| FAILURE (FINO-Net) | LOW PRIORITY | REJECTED |
| ALFA | LOW PRIORITY | REJECTED |
| NIST two-robot workcell process and robot data | NOT SUITABLE | REJECTED |
| Motor-Current Dataset for Cycle-Level Payload Estimation on Two KUKA KR3 Robots | NOT SUITABLE | REJECTED |

## Scientific limitations

- Every additional dataset covers one robot setup.
- Scores cannot be compared across datasets.
- No severity labels exist in the additional datasets.
- Models detect or classify events and do not predict failures in advance.
- voraus-AD is licensed for non-commercial use only.

## Reports

- `reports/phase8a_anomaly_detection_results.md`
- `reports/phase8a_completion_summary.md`
- `reports/phase8a_computational_audit.md`
- `reports/phase8a_cross_dataset_evaluation.md`
- `reports/phase8a_cross_robot_generalisation.md`
- `reports/phase8a_dataset_comparison.csv`
- `reports/phase8a_dataset_integrity.md`
- `reports/phase8a_dataset_registry.md`
- `reports/phase8a_dataset_research.md`
- `reports/phase8a_download_status.md`
- `reports/phase8a_existing_dataset_audit.md`
- `reports/phase8a_explainability.md`
- `reports/phase8a_feature_engineering.md`
- `reports/phase8a_initial_project_audit.md`
- `reports/phase8a_leakage_audit.md`
- `reports/phase8a_me_ad_evaluation.md`
- `reports/phase8a_model_results.md`
- `reports/phase8a_model_version_manifest.md`
- `reports/phase8a_severity_feasibility.md`
- `reports/phase8a_task_compatibility.md`
- `reports/phase8a_test_results.txt`
