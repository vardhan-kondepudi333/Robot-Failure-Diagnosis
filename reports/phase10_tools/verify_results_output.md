| Metric | Phase 9 value | Source value | Source file | Status | Note |
|---|---|---|---|---|---|
| Handover test macro F1 | 0.487 | 0.4870 | phase7_artifacts/test_metrics.csv | MATCH |  |
| Handover test accuracy | 0.500 | 0.5000 | phase7_artifacts/test_metrics.csv | MATCH |  |
| Handover usable test trials | 148 | 148 | phase7_artifacts/test_metrics.csv | MATCH | 151 labelled; 3 flat recordings excluded (phase7_completion_summary.md) |
| voraus-AD repeated-settings macro F1 (optimistic, not served) | 0.975 | 0.9747 | phase8a_artifacts/model_results.csv | MATCH |  |
| voraus-AD unseen-settings macro F1 | 0.300 | 0.3004 | phase8a_artifacts/model_results.csv | MATCH |  |
| Cross-robot cross_HSR_to_Kinova_no_adaptation (macro F1 difference) | -0.395 | -0.3952 (CI -0.526 to -0.259) | phase7_artifacts/cross_robot_differences.csv | MATCH |  |
| Cross-robot cross_HSR_to_Kinova_target_normalised (macro F1 difference) | -0.399 | -0.3986 (CI -0.520 to -0.254) | phase7_artifacts/cross_robot_differences.csv | MATCH |  |
| Cross-robot cross_Kinova_to_HSR_no_adaptation (macro F1 difference) | -0.241 | -0.2408 (CI -0.348 to -0.131) | phase7_artifacts/cross_robot_differences.csv | MATCH |  |
| Cross-robot cross_Kinova_to_HSR_target_normalised (macro F1 difference) | -0.147 | -0.1472 (CI -0.263 to -0.030) | phase7_artifacts/cross_robot_differences.csv | MATCH |  |
| Cross-robot generalisation demonstrated? | No | No (all four CIs below zero) | phase7_cross_robot_results.md | MATCH |  |
| Macro F1 range (served classifiers) | 0.300 to 0.989 | 0.3004 to 0.9889 | phase9_consolidated_results.csv <- model_results.csv, nested_cv_summary.csv, test_metrics.csv | MATCH |  |
| AURSAD recordings in exact duplicate pairs | 964 | 964 | data/processed/additional_dataset_04/audit.json | MATCH | 60 conflicting pairs; 2042 -> 1500 |
| ME-AD official_task_1 Isolation Forest ROC-AUC / recall | 1.000 / 1.000 | 1.0000 / 1.0000 | phase8a_artifacts/anomaly_results.csv | MATCH | seen operations, served |
| ME-AD official_task_3 Isolation Forest ROC-AUC / recall | 0.719 / 0.020 | 0.7195 / 0.0200 | phase8a_artifacts/anomaly_results.csv | MATCH | seen operations, served |
| ME-AD official_task_7 Isolation Forest ROC-AUC / recall | 0.822 / 0.220 | 0.8220 / 0.2200 | phase8a_artifacts/anomaly_results.csv | MATCH | seen operations, served |
| ME-AD official_task_2 Isolation Forest ROC-AUC / recall | 0.067 / 1.000 | 0.0670 / 1.0000 | phase8a_artifacts/anomaly_results.csv | MATCH | unseen operations, not served |
| ME-AD official_task_4 Isolation Forest ROC-AUC / recall | 0.612 / 0.920 | 0.6120 / 0.9200 | phase8a_artifacts/anomaly_results.csv | MATCH | unseen operations, not served |
| ME-AD official_task_5 Isolation Forest ROC-AUC / recall | 0.433 / 1.000 | 0.4330 / 1.0000 | phase8a_artifacts/anomaly_results.csv | MATCH | unseen operations, not served |
| ME-AD official_task_6 Isolation Forest ROC-AUC / recall | 0.162 / 1.000 | 0.1615 / 1.0000 | phase8a_artifacts/anomaly_results.csv | MATCH | unseen operations, not served |
| Severity index name and scope | Experimental Abnormality Severity Index; UCI only; not physical damage | renamed "Experimental Abnormality Severity Index"; no calibration against physical damage | severity_reanalysis.md | MATCH |  |
| Paper states no failure prediction | diagnosis, not prognosis | present | phase9_research_paper.md | MATCH |  |

MATCH 21 / 21
