# Phase 8A Cross-Dataset Evaluation

**No cross-dataset failure model was trained.** No two datasets share both a robot and a failure definition, so transfer results would not be scientifically valid.

## Compatibility review

| Dataset | Robot | Signals | Rate | Failure labels |
|---|---|---|---|---|
| uci_robot_execution_failures | Not named in documentation | Wrist force and torque, uncalibrated counts | 15 samples per window | Post-failure grasp and motion categories |
| handover_failure_detection | Toyota HSR, Kinova Gen3 | Wrist wrench, units undocumented | Variable, resampled to 100 Hz | Handover outcomes |
| additional_dataset_01 | UR3 | Joint current, speed, tool current | About 1 Hz | Grip loss, protective stop |
| additional_dataset_02 | Yu-Cobot | 130 joint, motor and electrical signals | 100 Hz | 12 pick-and-place anomaly types |
| additional_dataset_03 | KUKA LWR4+ | External joint torque on 7 joints (Nm) | 1 kHz | Collision, intentional contact, free motion |
| additional_dataset_04 | UR3e | Joint current, TCP force and torque, speed, acceleration | 100 Hz | Screwdriving failures |
| additional_dataset_05 | Mitsubishi RV-7FM | Joint velocity, acceleration and motor torque (Nm) | About 281 Hz | Healthy and faulty joint 3 lubrication cycles |

## Experiment status

| Experiment | Status | Reason |
|---|---|---|
| Same-robot cross-dataset performance | NOT SUPPORTED | No two datasets use the same robot. UR3 and UR3e are related models, and their failure labels do not match. |
| Different-robot failure transfer | NOT SUPPORTED | No failure category is shared between any two robots across these datasets. |
| Sensor-domain difference, UR3 and UR3e joint current | COMPLETED | Measured on normal operation only, using one instantaneous sample per second. |
| Failure-category compatibility | COMPLETED | Reviewed across all datasets. No category has a matching definition. |
| Feature distribution shift | COMPLETED | Measured for the only pair with a shared signal type. |
| Performance degradation across platforms | NOT SUPPORTED | This needs one failure task with labels on at least two platforms. Handover is the only such task, and Phase 7 already reports that result. |

## Measured sensor-domain shift: UR3 and UR3e joint current

Normal operation only, using one instantaneous sample per second from each dataset. The tasks and payloads differ, so this measures dataset shift and does not isolate a robot-model effect.

| Channel | UR3 mean | UR3e mean | UR3 SD | UR3e SD | Wasserstein distance (pooled SD) |
|---|---|---|---|---|---|
| joint_0 | -0.055 | -0.026 | 0.844 | 0.278 | 0.414 |
| joint_1 | -2.290 | -0.863 | 0.794 | 1.429 | 0.995 |
| joint_2 | -1.194 | -0.561 | 0.605 | 1.149 | 0.595 |
| joint_3 | -0.596 | -0.000 | 0.512 | 0.639 | 0.901 |
| joint_4 | -0.023 | 0.030 | 0.635 | 0.308 | 0.404 |
| joint_5 | 0.003 | 0.036 | 0.130 | 0.180 | 0.248 |

A classifier separated the two recordings with group-aware ROC-AUC **0.998** (SD 0.001, 5.0 folds). A value near 0.5 would indicate similar distributions. This shows a large shift, so these feature vectors should not be pooled.

Cross-robot generalisation is **not demonstrated** by Phase 8A.
