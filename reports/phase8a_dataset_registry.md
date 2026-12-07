# Phase 8A Dataset Registry

The registry is stored in `data/metadata/dataset_registry.json` and is read through `health_monitoring/registry_interface.py`. `MultiDatasetPredictionInterface` is the single entry point: it routes each request to exactly one registered pipeline and returns the predicted class, confidence, anomaly result, severity status, local explanation, input validation status, dataset version and model version. Each dataset and candidate carries a lifecycle status from RESEARCHED to INTEGRATED, or BLOCKED or REJECTED. It records each dataset's source, robot, sensor format, tasks, preprocessing module, feature schema, model path, model hash, validation method, metrics and limitations. Each model hash is checked before loading.

**Rule:** Each model belongs to one dataset and task. Models are never combined across datasets.

| Dataset ID | Name | Robot | Task | Type | Preprocessing | Model | Score | Metric |
|---|---|---|---|---|---|---|---|---|
| uci_robot_execution_failures | UCI Robot Execution Failures | Not named in documentation | LP1 | classification | preprocessing.phase5_dataset | models/saved/phase5/lp1_final_bundle.joblib | 0.968 | macro F1 |
| uci_robot_execution_failures | UCI Robot Execution Failures | Not named in documentation | LP2 | classification | preprocessing.phase5_dataset | models/saved/phase5/lp2_final_bundle.joblib | 0.486 | macro F1 |
| uci_robot_execution_failures | UCI Robot Execution Failures | Not named in documentation | LP3 | classification | preprocessing.phase5_dataset | models/saved/phase5/lp3_final_bundle.joblib | 0.667 | macro F1 |
| uci_robot_execution_failures | UCI Robot Execution Failures | Not named in documentation | LP4 | classification | preprocessing.phase5_dataset | models/saved/phase5/lp4_final_bundle.joblib | 0.948 | macro F1 |
| uci_robot_execution_failures | UCI Robot Execution Failures | Not named in documentation | LP5 | classification | preprocessing.phase5_dataset | models/saved/phase5/lp5_final_bundle.joblib | 0.733 | macro F1 |
| handover_failure_detection | Handover Failure Detection | Toyota HSR, Kinova Gen3 | outcome_classification | classification | handover.feature_extraction | models/saved/phase7/handover_models.joblib | 0.487 | macro F1 |
| additional_dataset_01 | UR3 CobotOps | Universal Robots UR3 | grip_lost | classification | additional_datasets.ur3_cobotops | models/saved/phase8a/additional_dataset_01_grip_lost.joblib | 0.597 | macro F1 |
| additional_dataset_01 | UR3 CobotOps | Universal Robots UR3 | protective_stop | classification | additional_datasets.ur3_cobotops | models/saved/phase8a/additional_dataset_01_protective_stop.joblib | 0.756 | macro F1 |
| additional_dataset_01 | UR3 CobotOps | Universal Robots UR3 | abnormal_state | anomaly_detection | additional_datasets.ur3_cobotops | models/saved/phase8a/additional_dataset_01_abnormal_state.joblib | 0.583 | ROC-AUC |
| additional_dataset_02 | voraus-AD | Yu-Cobot 6-axis collaborative arm | failure_diagnosis_unseen_settings | classification | additional_datasets.voraus_ad | models/saved/phase8a/additional_dataset_02_failure_diagnosis_unseen_settings.joblib | 0.300 | macro F1 |
| additional_dataset_02 | voraus-AD | Yu-Cobot 6-axis collaborative arm | anomaly_detection | anomaly_detection | additional_datasets.voraus_ad | models/saved/phase8a/additional_dataset_02_anomaly_detection.joblib | 0.720 | ROC-AUC |
| additional_dataset_03 | KUKA LWR4+ Joint Torque Collisions | KUKA LWR4+ 7-axis arm | contact_classification | classification | additional_datasets.kuka_collisions | models/saved/phase8a/additional_dataset_03_contact_classification.joblib | 0.989 | macro F1 |
| additional_dataset_04 | AURSAD | Universal Robots UR3e with OnRobot Screwdriver | screw_failure_diagnosis | classification | additional_datasets.aursad | models/saved/phase8a/additional_dataset_04_screw_failure_diagnosis.joblib | 0.494 | macro F1 |
| additional_dataset_04 | AURSAD | Universal Robots UR3e with OnRobot Screwdriver | anomaly_detection | anomaly_detection | additional_datasets.aursad | models/saved/phase8a/additional_dataset_04_anomaly_detection.joblib | 0.660 | ROC-AUC |
| additional_dataset_05 | ME-AD | Mitsubishi Electric RV-7FM-D1-S15 6-axis arm | official_task_1 | anomaly_detection | additional_datasets.me_ad | models/saved/phase8a/additional_dataset_05_official_task_1.joblib | 1.000 | ROC-AUC |
| additional_dataset_05 | ME-AD | Mitsubishi Electric RV-7FM-D1-S15 6-axis arm | official_task_3 | anomaly_detection | additional_datasets.me_ad | models/saved/phase8a/additional_dataset_05_official_task_3.joblib | 0.719 | ROC-AUC |
| additional_dataset_05 | ME-AD | Mitsubishi Electric RV-7FM-D1-S15 6-axis arm | official_task_7 | anomaly_detection | additional_datasets.me_ad | models/saved/phase8a/additional_dataset_05_official_task_7.joblib | 0.822 | ROC-AUC |

UCI and Handover remain served by `health_monitoring/unified_interface.py`. The dashboard has not been built.
