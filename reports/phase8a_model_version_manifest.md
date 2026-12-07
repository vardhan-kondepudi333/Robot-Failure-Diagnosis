# Phase 8A Model Version Manifest

The machine-readable manifest is `data/metadata/model_manifest.json`. Each served model records its file checksum, the checksum-based version of its raw data, a hash of its ordered feature names, a hash of its preprocessing module, its training configuration and its training time. The registry rejects a model whose file checksum differs from the manifest.

| Dataset | Task | Model version | Dataset version | Feature schema | Features | Preprocessing version | Algorithm | Trained |
|---|---|---|---|---|---|---|---|---|
| additional_dataset_01 | grip_lost | 48b4164f8c40 | 4fd5f34f266a | 2c7185910aa3 | 39 | 4758c5599efd | Random_Forest | 2026-11-18 22:02:22 |
| additional_dataset_01 | protective_stop | b5575a2e41da | 4fd5f34f266a | 2c7185910aa3 | 39 | 4758c5599efd | Gradient_Boosting | 2026-11-18 22:02:45 |
| additional_dataset_01 | abnormal_state | bc88f82351ab | 4fd5f34f266a | 2c7185910aa3 | 39 | 4758c5599efd | Isolation_Forest | 2026-11-18 22:02:47 |
| additional_dataset_02 | failure_diagnosis_unseen_settings | d1b64974e0bf | 8493f96fb379 | 6e93759ccde6 | 650 | 831c3925c7c7 | Random_Forest | 2026-11-18 22:15:21 |
| additional_dataset_02 | anomaly_detection | fc3f71038921 | 8493f96fb379 | 6e93759ccde6 | 650 | 831c3925c7c7 | Isolation_Forest | 2026-11-18 22:12:30 |
| additional_dataset_03 | contact_classification | 026833cb01e9 | 42f0e794dee3 | e031e7102aa5 | 56 | f7668a69a851 | Random_Forest | 2026-11-18 23:30:11 |
| additional_dataset_04 | screw_failure_diagnosis | 10dacdb464e9 | db5daec9def8 | 609638243eb0 | 105 | c0656bf3304f | Logistic_Regression | 2026-11-18 23:34:02 |
| additional_dataset_04 | anomaly_detection | 53c5bf2c78d8 | db5daec9def8 | 609638243eb0 | 105 | c0656bf3304f | Isolation_Forest | 2026-11-18 23:34:03 |
| additional_dataset_05 | official_task_1 | f60dc4a22875 | 985b5b189bd3 | ea324013d7d1 | 48 | 32338b869e5b | Isolation_Forest | 2026-11-19 01:04:45 |
| additional_dataset_05 | official_task_3 | dbbaa50223fb | 985b5b189bd3 | ea324013d7d1 | 48 | 32338b869e5b | Isolation_Forest | 2026-11-19 01:04:57 |
| additional_dataset_05 | official_task_7 | b7631af6754e | 985b5b189bd3 | ea324013d7d1 | 48 | 32338b869e5b | Isolation_Forest | 2026-11-19 01:05:13 |

Earlier model files were not overwritten. Phase 5 and Phase 7 models are unchanged, and the Phase 8A backup in `backups/pre_me_ad_20261119/` keeps the models saved before ME-AD was added.
