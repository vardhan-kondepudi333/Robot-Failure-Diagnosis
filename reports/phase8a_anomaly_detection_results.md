# Phase 8A Anomaly Detection Results

Detectors were fitted on normal training data only. Each threshold is the 95th percentile of normal validation scores, so no test label set a threshold. Isolation Forest was chosen in advance as the saved model. PR-AUC is computed for the saved models by rescoring their test data.

A detector is marked impractical when its false-positive rate exceeds 0.2 or its recall is below 0.3.

| Dataset | Task | Detector | Precision | Recall | F1 | Specificity | False-positive rate | False-negative rate | ROC-AUC | PR-AUC | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| UR3 CobotOps | abnormal_state | Isolation_Forest (saved) | 0.109 | 0.106 | 0.108 | 0.920 | 0.080 | 0.894 | 0.583 | 0.109 | Misses most anomalies |
| UR3 CobotOps | abnormal_state | One_Class_SVM | 0.145 | 0.169 | 0.156 | 0.908 | 0.092 | 0.831 | 0.528 | n/a | Misses most anomalies |
| UR3 CobotOps | abnormal_state | Mahalanobis | 0.131 | 0.156 | 0.142 | 0.904 | 0.096 | 0.844 | 0.630 | n/a | Misses most anomalies |
| voraus-AD | anomaly_detection | Isolation_Forest (saved) | 0.781 | 0.674 | 0.724 | 0.659 | 0.341 | 0.326 | 0.720 | 0.820 | Too many false alarms for practical use |
| voraus-AD | anomaly_detection | One_Class_SVM | 0.656 | 0.959 | 0.779 | 0.095 | 0.905 | 0.041 | 0.762 | n/a | Too many false alarms for practical use |
| voraus-AD | anomaly_detection | Mahalanobis | 0.674 | 1.000 | 0.805 | 0.129 | 0.871 | 0.000 | 0.954 | n/a | Too many false alarms for practical use |
| AURSAD | anomaly_detection | Isolation_Forest (saved) | 0.364 | 0.049 | 0.087 | 0.968 | 0.032 | 0.951 | 0.660 | 0.396 | Misses most anomalies |
| AURSAD | anomaly_detection | One_Class_SVM | 0.750 | 0.074 | 0.135 | 0.991 | 0.009 | 0.926 | 0.728 | n/a | Misses most anomalies |
| AURSAD | anomaly_detection | Mahalanobis | 0.571 | 0.049 | 0.091 | 0.986 | 0.014 | 0.951 | 0.708 | n/a | Misses most anomalies |
| ME-AD | official_task_1 | Isolation_Forest (saved) | 0.862 | 1.000 | 0.926 | 0.800 | 0.200 | 0.000 | 1.000 | 1.000 | Usable within this dataset |
| ME-AD | official_task_1 | One_Class_SVM | 0.714 | 1.000 | 0.833 | 0.500 | 0.500 | 0.000 | 1.000 | n/a | Too many false alarms for practical use |
| ME-AD | official_task_1 | Mahalanobis | 0.694 | 1.000 | 0.820 | 0.450 | 0.550 | 0.000 | 1.000 | n/a | Too many false alarms for practical use |
| ME-AD | official_task_2 | Isolation_Forest (saved) | 0.556 | 1.000 | 0.714 | 0.000 | 1.000 | 0.000 | 0.067 | 0.369 | Too many false alarms for practical use |
| ME-AD | official_task_2 | One_Class_SVM | 0.556 | 1.000 | 0.714 | 0.000 | 1.000 | 0.000 | 0.500 | n/a | Too many false alarms for practical use |
| ME-AD | official_task_2 | Mahalanobis | 0.556 | 1.000 | 0.714 | 0.000 | 1.000 | 0.000 | 0.076 | n/a | Too many false alarms for practical use |
| ME-AD | official_task_3 | Isolation_Forest (saved) | 0.333 | 0.020 | 0.038 | 0.950 | 0.050 | 0.980 | 0.719 | 0.667 | Misses most anomalies |
| ME-AD | official_task_3 | One_Class_SVM | 0.877 | 1.000 | 0.935 | 0.825 | 0.175 | 0.000 | 0.977 | n/a | Usable within this dataset |
| ME-AD | official_task_3 | Mahalanobis | 0.833 | 1.000 | 0.909 | 0.750 | 0.250 | 0.000 | 0.975 | n/a | Too many false alarms for practical use |
| ME-AD | official_task_4 | Isolation_Forest (saved) | 0.575 | 0.920 | 0.708 | 0.150 | 0.850 | 0.080 | 0.612 | 0.654 | Too many false alarms for practical use |
| ME-AD | official_task_4 | One_Class_SVM | 0.556 | 1.000 | 0.714 | 0.000 | 1.000 | 0.000 | 0.997 | n/a | Too many false alarms for practical use |
| ME-AD | official_task_4 | Mahalanobis | 0.556 | 1.000 | 0.714 | 0.000 | 1.000 | 0.000 | 0.996 | n/a | Too many false alarms for practical use |
| ME-AD | official_task_5 | Isolation_Forest (saved) | 0.556 | 1.000 | 0.714 | 0.000 | 1.000 | 0.000 | 0.433 | 0.527 | Too many false alarms for practical use |
| ME-AD | official_task_5 | One_Class_SVM | 0.556 | 1.000 | 0.714 | 0.000 | 1.000 | 0.000 | 0.500 | n/a | Too many false alarms for practical use |
| ME-AD | official_task_5 | Mahalanobis | 0.556 | 1.000 | 0.714 | 0.000 | 1.000 | 0.000 | 0.417 | n/a | Too many false alarms for practical use |
| ME-AD | official_task_6 | Isolation_Forest (saved) | 0.556 | 1.000 | 0.714 | 0.000 | 1.000 | 0.000 | 0.162 | 0.391 | Too many false alarms for practical use |
| ME-AD | official_task_6 | One_Class_SVM | 0.556 | 1.000 | 0.714 | 0.000 | 1.000 | 0.000 | 0.500 | n/a | Too many false alarms for practical use |
| ME-AD | official_task_6 | Mahalanobis | 0.556 | 1.000 | 0.714 | 0.000 | 1.000 | 0.000 | 0.468 | n/a | Too many false alarms for practical use |
| ME-AD | official_task_7 | Isolation_Forest (saved) | 1.000 | 0.220 | 0.361 | 1.000 | 0.000 | 0.780 | 0.822 | 0.865 | Misses most anomalies |
| ME-AD | official_task_7 | One_Class_SVM | 0.889 | 0.960 | 0.923 | 0.850 | 0.150 | 0.040 | 0.974 | n/a | Usable within this dataset |
| ME-AD | official_task_7 | Mahalanobis | 0.857 | 0.960 | 0.906 | 0.800 | 0.200 | 0.040 | 0.981 | n/a | Usable within this dataset |

Local Outlier Factor was not added, because three detectors were already reported for every task and adding more after seeing test results would invite selection on the test set.
