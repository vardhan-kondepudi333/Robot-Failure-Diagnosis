# Phase 8B Dashboard Features

| # | Page | What it does | Notes on scientific scope |
|---|---|---|---|
| 1 | System Overview | Counts of integrated datasets (7), named platforms (7), trained models (17), tasks (17), anomaly detectors (10 = 6 Phase 8A + 4 Phase 5), severity modules (1), session predictions; dataset cards grouped into failure classification, anomaly detection, manipulation failure detection, collision detection and other monitoring tasks | Counts are computed from the registry and model files. Non-integrated candidates are listed separately and not counted |
| 2 | Dataset & Robot Selection | Dataset, robot platform, task, classification model, anomaly detector; shows input schema, feature schema (ordered list), preprocessing module, label mapping, supported tasks and model status | Shows MODEL NOT AVAILABLE where a task has no model; no fallback |
| 3 | Failure Classification | Inputs A-D, validation table, predicted category, uncalibrated confidence, model identifier, important features, timestamp, report downloads; batch tables for multi-row CSVs | Classification tasks only |
| 4 | Health Monitoring | Eight outputs for one input, each with a status label: classification, normal/abnormal, anomaly score, experimental severity, features, confidence, model information, validation | Other tasks of the same dataset are run only when they share the exact feature schema; ME-AD tasks are never mixed. No combined health percentage |
| 5 | Anomaly Detection | Table of the 10 validated detectors with threshold, threshold policy, false-positive rate, recall and ROC-AUC; scoring with gauge, decision and signal effects | Each detector's main limitation is stated. KUKA and Handover have no detector |
| 6 | Severity Assessment | Index, category relative to the task's normal reference, term breakdown, peak force / squared force / peak torque, formula, reference histogram, limitations | UCI only; all others NOT AVAILABLE |
| 7 | Explainable AI | Global importance, top five, per-channel contribution, per-class comparison, model-specific importance (impurity, TreeSHAP), local explanation of the latest prediction | Only methods each phase computed; others NOT EVALUATED; causation disclaimer |
| 8 | Model Performance | Per dataset: accuracy, macro / weighted F1, balanced accuracy, precision, recall, ROC-AUC, CIs, confusion matrices, sample counts, validation method; all anomaly detectors with FPR, FNR, PR-AUC | Result types labelled TEST / NESTED CV / VALIDATION; training scores not reported; no cross-dataset ranking. Handover 0.487 / 0.500 / 148 and voraus-AD 0.300 preserved |
| 9 | Cross-Robot Analysis | Platform comparison, Handover within- vs cross-robot macro F1 with CIs, differences, cross-dataset experiment statuses, voraus known vs unseen settings, ME-AD seen vs unseen operations, UR3 vs UR3e channel shift and domain ROC-AUC | States "not demonstrated" and gives the reasons documented in Phase 7 |
| 10 | Dataset Explorer | Observations, platform, channels, units, sampling rate, calibration, structure, feature names, missing values, duplicate audit, class distribution, data dictionary, citation | Test partitions shown as totals only |
| 11 | Sensor Visualisation | Channel selection, time-window slider, multi-channel plot, statistics, normal vs abnormal comparison | Cached train/validation recordings only; units and rates only where documented; ME-AD comparison NOT AVAILABLE (faulty cycles are test data) |
| 12 | Prediction History | Session table, filters by dataset and platform, CSV export, individual report view and download | Session only; not telemetry |

## Input methods

| Method | UCI | Handover | Phase 8A datasets |
|---|---|---|---|
| A. CSV upload | 15 x 6 (header optional) or 1 x 90 | `timestamp_s,Fx..Tz` + chosen R2H/H2R | Named feature rows; raw rows for UR3; raw 1024 x 7 window for KUKA |
| B. Manual entry | Editable 15 x 6 grid | Not appropriate (refused with reason) | Editable feature table |
| C. Demonstration sample | One record per class | The two sample-archive training trials | One record per class, validation preferred |
| D. Permitted stored record | All Phase 5 records | Same two trials | All training and validation rows of the task's own split |

## Status vocabulary

NORMAL, ABNORMAL, WARNING, UNSUPPORTED INPUT, MODEL UNAVAILABLE, NOT EVALUATED, plus NOT AVAILABLE for unsupported capabilities. A status is shown only when a model or validated calculation supports it.
