# Phase 8A Computational Audit

Measured on this computer by `additional_datasets.verification`. Peak memory counts Python allocations traced by `tracemalloc`, so the real process total is higher.

## Loading and feature extraction

| Dataset | Stage | Seconds | Peak traced memory (MB) | Rows | Saved features reproduced |
|---|---|---|---|---|---|
| UR3 CobotOps | load, clean and extract features | 5.3 | 19 | 7355 | True |
| voraus-AD | load and extract features | 27.2 | 98 | 2122 | True |
| KUKA LWR4+ Joint Torque Collisions | load, deduplicate and extract features | 160.0 | 17 | 28641 | True |
| AURSAD | load, deduplicate and extract features | 11.9 | 624 | 1500 | True |
| ME-AD | parse, clean and extract Task 1 (480 recordings) | 5.6 | 55 | 120 | True |

The most expensive stage was KUKA LWR4+ Joint Torque Collisions (160 s).

## Training, inference and model size

Training time is a refit of the saved configuration on its training partition. Inference time is the average per observation over the test partition.

| Dataset | Task | Model | Training rows | Training seconds | Inference ms per observation | Model MB |
|---|---|---|---|---|---|---|
| UR3 CobotOps | grip_lost | Random_Forest | 4031 | 0.90 | 0.045 | 1.26 |
| UR3 CobotOps | protective_stop | Gradient_Boosting | 4031 | 4.52 | 0.006 | 0.13 |
| voraus-AD | failure_diagnosis_unseen_settings | Random_Forest | 743 | 0.90 | 0.398 | 1.10 |
| voraus-AD | failure_diagnosis_known_settings | Gradient_Boosting | 704 | 78.68 | 0.121 | 1.11 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | Random_Forest | 17200 | 3.84 | 0.017 | 5.57 |
| AURSAD | screw_failure_diagnosis | Logistic_Regression | 890 | 0.26 | 0.010 | 0.01 |
| UR3 CobotOps | abnormal_state | Isolation_Forest | 3768 | 0.45 | 0.016 | 0.91 |
| voraus-AD | anomaly_detection | Isolation_Forest | 758 | 0.38 | 0.033 | 1.07 |
| AURSAD | anomaly_detection | Isolation_Forest | 640 | 0.38 | 0.073 | 0.91 |
| ME-AD | official_task_1 | Isolation_Forest | 20 | 0.35 | 0.153 | 0.16 |
| ME-AD | official_task_2 | Isolation_Forest | 20 | 0.35 | 0.141 | 0.16 |
| ME-AD | official_task_3 | Isolation_Forest | 20 | 0.36 | 0.171 | 0.15 |
| ME-AD | official_task_4 | Isolation_Forest | 20 | 0.37 | 0.185 | 0.15 |
| ME-AD | official_task_5 | Isolation_Forest | 20 | 0.37 | 0.149 | 0.16 |
| ME-AD | official_task_6 | Isolation_Forest | 20 | 0.38 | 0.218 | 0.16 |
| ME-AD | official_task_7 | Isolation_Forest | 20 | 0.37 | 0.200 | 0.15 |

## Raw file checking

Hashing and testing all 56 raw files took 154 s. Testing the ME-AD archive took the longest. Download durations were not logged, so only completion times are recorded in `data/raw/phase8a_download_status.json`.
