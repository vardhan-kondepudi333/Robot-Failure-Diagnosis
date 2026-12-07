# Phase 8A Initial Project Audit

This audit records the project state when the expanded Phase 8A brief was received. Earlier work was continued, not restarted.

## Completed work

- Phases 1 to 5: UCI audit, preprocessing, models, anomaly detection, experimental severity index, explainability and nested validation.
- Phases 6 and 7: Handover ingestion, integrity checks, features, frozen model and one-time test evaluation.
- Phase 8A: research of 14 candidates, and download, pipelines and evaluation of 5 additional datasets, including ME-AD.

## Datasets and pipelines

| Dataset ID | Name | Status | Served tasks |
|---|---|---|---|
| uci_robot_execution_failures | UCI Robot Execution Failures | INTEGRATED | LP1, LP2, LP3, LP4, LP5 |
| handover_failure_detection | Handover Failure Detection | INTEGRATED | outcome_classification |
| additional_dataset_01 | UR3 CobotOps | INTEGRATED | abnormal_state, grip_lost, protective_stop |
| additional_dataset_02 | voraus-AD | INTEGRATED | anomaly_detection, failure_diagnosis_unseen_settings |
| additional_dataset_03 | KUKA LWR4+ Joint Torque Collisions | INTEGRATED | contact_classification |
| additional_dataset_04 | AURSAD | INTEGRATED | anomaly_detection, screw_failure_diagnosis |
| additional_dataset_05 | ME-AD | INTEGRATED | official_task_1, official_task_3, official_task_7 |

## Current downloads

None: no download process is running, and every planned download has finished.

## Raw data integrity

56 of 56 raw files match their published MD5 or recorded SHA-256 values. Archive tests are recorded in `data/metadata/checksums.json`.

## Frozen Phase 7 files

The 29 files hashed before Phase 8A (`backups/pre_phase8a_20261118/phase7_frozen_sha256.csv`) were rehashed: 29 of 29 are unchanged.

## Components added by the expanded brief

| Requested component | Status |
|---|---|
| Lifecycle status for every dataset and candidate | Added to data/metadata/dataset_registry.json |
| Download manifest and raw checksums | Added: data/metadata/download_manifest.json and checksums.json |
| Model version manifest | Added: data/metadata/model_manifest.json |
| Single prediction interface for all datasets | Added: MultiDatasetPredictionInterface |
| Leakage, severity, compatibility, computational and explainability reports | Added |
| Independent reproduction of reported scores | Added |

## Structure differences from the suggested layout

- Additional datasets keep the identifiers `additional_dataset_01` to `additional_dataset_05` requested by the first Phase 8A brief. The registry maps each identifier to its dataset name.
- Pipelines live in `additional_datasets/`, one module per dataset, instead of a `datasets/` folder of four files each.
- UCI and Handover raw files stay where the frozen pipelines read them. Pointer files sit in `data/raw/uci_robot_execution_failures/` and `data/raw/handover_failure_detection/`.

These were kept because moving files would break frozen, tested pipelines without changing any result.

## Outstanding problems

- RoAD and the Franka contact dataset require manual download.
- No dataset supports a valid cross-robot or cross-dataset failure-transfer experiment.
