# Phase 8A Model Results

**Scores from different datasets must not be compared to rank models.** Each dataset has its own robot, labels, class balance and validation design.

Candidates were Logistic Regression, RBF SVM, Random Forest, Extra Trees, Gradient Boosting and KNN. Each model was fitted on training data, selected by validation macro F1, and scored once on test data. Confidence intervals resample whole groups.

## Classification

| Dataset | Task | Model | Test rows | Macro F1 | Macro F1 95% CI | Weighted F1 | Accuracy | Balanced accuracy | Precision | Recall | ROC-AUC | Majority macro F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| UR3 CobotOps | grip_lost | Random_Forest | 1887 | 0.597 | 0.513 to 0.688 | 0.961 | 0.968 | 0.569 | 0.678 | 0.569 | 0.735 | 0.493 |
| UR3 CobotOps | protective_stop | Gradient_Boosting | 1887 | 0.756 | 0.711 to 0.802 | 0.949 | 0.951 | 0.739 | 0.775 | 0.739 | 0.929 | 0.485 |
| voraus-AD | failure_diagnosis_unseen_settings | Random_Forest | 190 | 0.300 | 0.119 to 0.337 | 0.380 | 0.368 | 0.306 | 0.319 | 0.306 | 0.759 | 0.018 |
| voraus-AD | failure_diagnosis_known_settings | Gradient_Boosting | 235 | 0.975 | 0.825 to 0.998 | 0.987 | 0.987 | 0.971 | 0.982 | 0.971 | 0.999 | 0.041 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | Random_Forest | 5741 | 0.989 | 0.984 to 0.993 | 0.989 | 0.989 | 0.989 | 0.988 | 0.989 | 0.996 | 0.221 |
| AURSAD | screw_failure_diagnosis | Logistic_Regression | 300 | 0.494 | 0.376 to 0.553 | 0.620 | 0.567 | 0.531 | 0.496 | 0.531 | 0.748 | 0.211 |

## How to read each result

| Dataset | Task | Note | Validation |
|---|---|---|---|
| UR3 CobotOps | grip_lost | Accuracy is inflated by rare events, so use macro F1. | Chronological block split of whole cycles (60/20/20); selection on validation; one test evaluation |
| UR3 CobotOps | protective_stop | Accuracy is inflated by rare events, so use macro F1. | Chronological block split of whole cycles (60/20/20); selection on validation; one test evaluation |
| voraus-AD | failure_diagnosis_unseen_settings | Primary diagnosis result. Whole recording settings are unseen during training. | Whole recording settings held out per class; selection on validation; one test evaluation |
| voraus-AD | failure_diagnosis_known_settings | OPTIMISTIC CHECK ONLY. Do not quote this as performance. | OPTIMISTIC: stratified sample-level split in which the same recording settings appear in train and test |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | Probably optimistic: the source has no session identifiers. | File-order blocks of 50 windows (60/20/20 per class); selection on validation; one test evaluation |
| AURSAD | screw_failure_diagnosis | Measured after removing duplicate and conflicting recordings. | Chronological blocks of 10 consecutive samples per class (60/20/20); selection on validation; one test evaluation |

## Anomaly detection

Detectors were fitted on normal training data, and each threshold is the 95th percentile of normal validation scores. All detectors are shown. Isolation Forest was chosen in advance as the saved model, so test results did not select a detector.

| Dataset | Detector | Test rows | Precision | Recall | F1 | False-positive rate | False-negative rate | ROC-AUC | Mean ROC-AUC by anomaly type |
|---|---|---|---|---|---|---|---|---|---|
| UR3 CobotOps | Isolation_Forest (saved) | 1887 | 0.109 | 0.106 | 0.108 | 0.080 | 0.894 | 0.583 | n/a |
| UR3 CobotOps | One_Class_SVM | 1887 | 0.145 | 0.169 | 0.156 | 0.092 | 0.831 | 0.528 | n/a |
| UR3 CobotOps | Mahalanobis | 1887 | 0.131 | 0.156 | 0.142 | 0.096 | 0.844 | 0.630 | n/a |
| voraus-AD | Isolation_Forest (saved) | 1174 | 0.781 | 0.674 | 0.724 | 0.341 | 0.326 | 0.720 | 0.732 |
| voraus-AD | One_Class_SVM | 1174 | 0.656 | 0.959 | 0.779 | 0.905 | 0.041 | 0.762 | 0.758 |
| voraus-AD | Mahalanobis | 1174 | 0.674 | 1.000 | 0.805 | 0.871 | 0.000 | 0.954 | 0.963 |
| AURSAD | Isolation_Forest (saved) | 300 | 0.364 | 0.049 | 0.087 | 0.032 | 0.951 | 0.660 | 0.618 |
| AURSAD | One_Class_SVM | 300 | 0.750 | 0.074 | 0.135 | 0.009 | 0.926 | 0.728 | 0.687 |
| AURSAD | Mahalanobis | 300 | 0.571 | 0.049 | 0.091 | 0.014 | 0.951 | 0.708 | 0.667 |
| ME-AD | Isolation_Forest (saved) | 90 | 0.862 | 1.000 | 0.926 | 0.200 | 0.000 | 1.000 | n/a |
| ME-AD | One_Class_SVM | 90 | 0.714 | 1.000 | 0.833 | 0.500 | 0.000 | 1.000 | n/a |
| ME-AD | Mahalanobis | 90 | 0.694 | 1.000 | 0.820 | 0.550 | 0.000 | 1.000 | n/a |
| ME-AD | Isolation_Forest (saved) | 90 | 0.556 | 1.000 | 0.714 | 1.000 | 0.000 | 0.067 | n/a |
| ME-AD | One_Class_SVM | 90 | 0.556 | 1.000 | 0.714 | 1.000 | 0.000 | 0.500 | n/a |
| ME-AD | Mahalanobis | 90 | 0.556 | 1.000 | 0.714 | 1.000 | 0.000 | 0.076 | n/a |
| ME-AD | Isolation_Forest (saved) | 90 | 0.333 | 0.020 | 0.038 | 0.050 | 0.980 | 0.719 | n/a |
| ME-AD | One_Class_SVM | 90 | 0.877 | 1.000 | 0.935 | 0.175 | 0.000 | 0.977 | n/a |
| ME-AD | Mahalanobis | 90 | 0.833 | 1.000 | 0.909 | 0.250 | 0.000 | 0.975 | n/a |
| ME-AD | Isolation_Forest (saved) | 90 | 0.575 | 0.920 | 0.708 | 0.850 | 0.080 | 0.612 | n/a |
| ME-AD | One_Class_SVM | 90 | 0.556 | 1.000 | 0.714 | 1.000 | 0.000 | 0.997 | n/a |
| ME-AD | Mahalanobis | 90 | 0.556 | 1.000 | 0.714 | 1.000 | 0.000 | 0.996 | n/a |
| ME-AD | Isolation_Forest (saved) | 90 | 0.556 | 1.000 | 0.714 | 1.000 | 0.000 | 0.433 | n/a |
| ME-AD | One_Class_SVM | 90 | 0.556 | 1.000 | 0.714 | 1.000 | 0.000 | 0.500 | n/a |
| ME-AD | Mahalanobis | 90 | 0.556 | 1.000 | 0.714 | 1.000 | 0.000 | 0.417 | n/a |
| ME-AD | Isolation_Forest (saved) | 90 | 0.556 | 1.000 | 0.714 | 1.000 | 0.000 | 0.162 | n/a |
| ME-AD | One_Class_SVM | 90 | 0.556 | 1.000 | 0.714 | 1.000 | 0.000 | 0.500 | n/a |
| ME-AD | Mahalanobis | 90 | 0.556 | 1.000 | 0.714 | 1.000 | 0.000 | 0.468 | n/a |
| ME-AD | Isolation_Forest (saved) | 90 | 1.000 | 0.220 | 0.361 | 0.000 | 0.780 | 0.822 | n/a |
| ME-AD | One_Class_SVM | 90 | 0.889 | 0.960 | 0.923 | 0.150 | 0.040 | 0.974 | n/a |
| ME-AD | Mahalanobis | 90 | 0.857 | 0.960 | 0.906 | 0.200 | 0.040 | 0.981 | n/a |

On voraus-AD, the detectors with high recall also flag most normal samples, which shows that normal behaviour shifts between the training setting and later recordings.

## Confusion matrices

### UR3 CobotOps: grip_lost

| True class | 0 | 1 |
|---|---|---|
| 0 | 1819 | 13 |
| 1 | 47 | 8 |

### UR3 CobotOps: protective_stop

| True class | 0 | 1 |
|---|---|---|
| 0 | 1740 | 39 |
| 1 | 54 | 54 |

### voraus-AD: failure_diagnosis_unseen_settings

| True class | axis_friction | axis_weight | can_weight | collision_cable | collision_carton | collision_foam | lose_can | motor_commutation | normal_operation | wobbling_station |
|---|---|---|---|---|---|---|---|---|---|---|
| axis_friction | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 19 | 0 |
| axis_weight | 0 | 18 | 0 | 3 | 0 | 0 | 12 | 0 | 0 | 0 |
| can_weight | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 12 | 0 |
| collision_cable | 3 | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 |
| collision_carton | 0 | 0 | 0 | 0 | 0 | 8 | 0 | 0 | 1 | 0 |
| collision_foam | 11 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8 | 0 |
| lose_can | 0 | 0 | 0 | 0 | 0 | 0 | 18 | 0 | 0 | 0 |
| motor_commutation | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 14 | 0 | 0 |
| normal_operation | 0 | 0 | 0 | 1 | 0 | 18 | 0 | 0 | 0 | 0 |
| wobbling_station | 0 | 0 | 0 | 0 | 5 | 15 | 0 | 0 | 0 | 0 |

### KUKA LWR4+ Joint Torque Collisions: contact_classification

| True class | accidental_collision | free_motion | intentional_contact |
|---|---|---|---|
| accidental_collision | 1342 | 18 | 0 |
| free_motion | 2 | 2807 | 39 |
| intentional_contact | 0 | 6 | 1527 |

### AURSAD: screw_failure_diagnosis

| True class | damaged_screw | extra_component | missing_screw | normal |
|---|---|---|---|---|
| damaged_screw | 3 | 3 | 1 | 19 |
| extra_component | 0 | 10 | 1 | 9 |
| missing_screw | 0 | 1 | 33 | 1 |
| normal | 68 | 24 | 3 | 124 |


Phase 7 Handover data, models and results were not used for any Phase 8A training or tuning.
