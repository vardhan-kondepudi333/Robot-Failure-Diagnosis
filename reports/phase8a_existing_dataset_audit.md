# Phase 8A Existing Dataset Audit

The project was inspected before Phase 8A changed anything. A backup is stored in `backups/pre_phase8a_20261118/`, including SHA-256 hashes of the frozen Phase 7 files.

## Existing datasets

| Dataset | Location | Records | Status |
|---|---|---|---|
| UCI Robot Execution Failures | data/raw/UCI_Robot_Failures | 463 raw records in LP1 to LP5 (461 after quarantine) | Complete |
| Handover Failure Detection | Project root archives | 589 trials (575 usable) | Complete |

The existing raw files were not moved, because the frozen pipelines read them from these locations. Pointer files were added in `data/raw/uci_robot_execution_failures/` and `data/raw/handover_failure_detection/`.

## Existing results

| Pipeline | Validation | Macro F1 |
|---|---|---|
| UCI LP1 | Nested CV | 0.968 |
| UCI LP2 | Nested CV | 0.486 |
| UCI LP3 | Nested CV | 0.667 |
| UCI LP4 | Nested CV | 0.948 |
| UCI LP5 | Nested CV | 0.733 |
| Handover outcomes | Frozen test evaluation | 0.487 |

## Code inspected

| Package | Python modules |
|---|---|
| preprocessing | 10 |
| feature_engineering | 7 |
| models | 5 |
| evaluation | 6 |
| anomaly_detection | 4 |
| severity_estimation | 3 |
| explainable_ai | 6 |
| health_monitoring | 5 |
| handover | 13 |
| tests | 17 |

## Saved models preserved

- `models/saved/phase5/lp1_final_bundle.joblib`
- `models/saved/phase5/lp2_final_bundle.joblib`
- `models/saved/phase5/lp3_final_bundle.joblib`
- `models/saved/phase5/lp4_final_bundle.joblib`
- `models/saved/phase5/lp5_final_bundle.joblib`
- `models/saved/phase7/frozen_manifest.json`
- `models/saved/phase7/handover_models.joblib`

## Interfaces and validation

- `health_monitoring/unified_interface.py` serves UCI and Handover predictions.
- `handover/archive_validator.py`, `handover/data_integrity.py` and `preprocessing/validation.py` validate existing data.
- The test suite had 313 passing tests before Phase 8A.
