# Phase 8B Prediction Interface

## Entry point

All predictions go through `health_monitoring.registry_interface.MultiDatasetPredictionInterface.predict(dataset_id, task, observation, robot_platform, model_id)`, the interface built in Phase 8A. The dashboard adds validation before it and a monitoring record after it.

## Validation checks (in order)

| Check | Failure result |
|---|---|
| File type (.csv / .txt) | UNSUPPORTED INPUT |
| File size (25 MB default) and emptiness | UNSUPPORTED INPUT |
| UTF-8 text, no binary content | UNSUPPORTED INPUT |
| CSV structure, row limits | UNSUPPORTED INPUT |
| Dataset identifier is INTEGRATED | UNSUPPORTED INPUT |
| Task is registered for the dataset | UNSUPPORTED INPUT |
| Robot platform matches the registry | UNSUPPORTED INPUT |
| Sensor dimensions (15 x 6; 1024 x 7; all registered features present) | UNSUPPORTED INPUT |
| Feature order (headerless feature rows refused; named columns reordered with a warning) | UNSUPPORTED INPUT or warning |
| Numeric values and missing values (never imputed by the dashboard) | UNSUPPORTED INPUT |
| Feature schema of computed raw features equals the saved bundle's | UNSUPPORTED INPUT |
| Model file present and SHA-256 matches | MODEL UNAVAILABLE |
| Requested model identifier matches the registered one | rejected by the interface |
| Any exception during scoring | MODEL UNAVAILABLE with the error text |

UCI windows outside the sensor range seen in training get VALID WITH WARNINGS (from the Phase 5 engine).

## Monitoring record

| Field | Source |
|---|---|
| predicted_category, confidence | classifier output; confidence is the uncalibrated `predict_proba` maximum (UCI: Phase 5 confidence model) |
| anomaly score, threshold, decision | Isolation Forest negative score vs the 95th percentile of normal validation (Phase 8A) or out-of-fold normal training scores (Phase 5) |
| validation false-positive rate | `reports/phase8a_artifacts/anomaly_results.csv` or `reports/validated_anomaly_results.csv` |
| severity | `ExperimentalAbnormalitySeverityIndex` (UCI only), percentile against the bundle's normal reference |
| important features | local occlusion from the existing interfaces |
| health status | anomaly decision for anomaly tasks; normal class vs other for classifiers; Phase 5 combined status for UCI LP1/2/4/5 (REVIEW REQUIRED shown as WARNING) |

## Held-out data rule

Demonstration and selectable records come only from training or validation partitions of the task's own Phase 8A split (`data_service.permitted_rows`, which raises `HeldOutAccessError` otherwise). voraus-AD diagnosis uses its held-out-settings split; ME-AD uses each official task's split. UCI offers Phase 5 records (no separate test set exists). Handover offers the two sample-archive training trials.

Validation scores reproduce exactly through the dashboard path (checked in tests for KUKA and AURSAD: 0.9921 and 0.5194).

## Input formats

- **UCI:** `Fx,Fy,Fz,Tx,Ty,Tz`, 15 rows (header optional), or one row of 90 values in the documented order.
- **Handover:** `timestamp_s,Fx,Fy,Fz,Tx,Ty,Tz`, non-decreasing timestamps, at least 0.5 s; choose robot platform and R2H/H2R.
- **Phase 8A feature rows:** header naming all registered features (39 / 650 / 56 / 105 / 48); extra metadata columns ignored; up to 500 rows. Templates can be downloaded from the upload panel.
- **UR3 raw rows:** `Current_J0..J5, Speed_J0..J5, Tool_current`.
- **KUKA raw window:** 1024 rows, `joint1..joint7` (Nm).
