# Phase 8B Visualisation Report

All charts are interactive Plotly figures drawn with one dark template (`dashboard/styles.py`). Every plotted value is either read from a saved result file, computed by a frozen model on the user's input, or copied unchanged from a cached source recording.

| Chart | Page | Data source |
|---|---|---|
| Local effect bars | Classification, Health, Anomaly, Explainability | Occlusion explanation returned with the prediction |
| Anomaly gauge (score vs threshold) | Health, Anomaly | Detector score and saved threshold |
| Severity term bars and normal-reference histogram | Severity | Index components; `severity_normal_reference` in the UCI bundle |
| Permutation, impurity and SHAP importance bars | Explainability | Phase 5 / 7 / 8A explainability artifacts |
| Per-class comparison | Explainability | `lpX_class_feature_comparison.csv`, `explain_class_importance.csv` |
| Metric bars with 95% CI | Performance, Cross-robot | `nested_cv_summary.csv`, `test_metrics.csv`, `model_results.csv` |
| Confusion heatmaps (counts, colour = row share) | Performance | Saved confusion matrices |
| Cross-robot difference bars | Cross-robot | `cross_robot_differences.csv` |
| ME-AD seen vs unseen ROC-AUC, UR3/UR3e channel shift | Cross-robot | `anomaly_results.csv`, `cross_dataset_channel_shift.csv` |
| Class distribution bars | Dataset Explorer | Processed feature tables (train/val by class, test as totals) |
| Multi-channel time series, normal vs abnormal overlay | Sensor Visualisation | `dashboard/demo_data` cache |

## Sensor cache (`dashboard/demo_data`)

Built by `python -m dashboard.build_demo_cache` with each dataset's own reader. The builder refuses any recording outside the training or validation partition.

| Dataset | Cached recordings | Time axis and units |
|---|---|---|
| UCI | read live from processed records (all 5 tasks) | time step (interval undocumented); uncalibrated counts |
| Handover | 2 sample-archive training trials | recorded timestamps (s); wrench units undocumented |
| UR3 CobotOps | all training and validation cycles | seconds from first cached row (~1 Hz); units undocumented |
| voraus-AD | 3 normal (official training setting) + 1 per anomaly class (diagnosis training partition) | source time column (s, 100 Hz file); documented per-signal units |
| KUKA LWR4+ | 4 training windows per class | ms at the documented 1 kHz; Nm |
| AURSAD | 2 normal + 1 per fault, training partition | row index / documented 100 Hz; source units |
| ME-AD | 4 healthy cycles of operation 1050 (training and validation) | sample index after cleaning (irregular time); Nm, rad/s, rad/s2 |

ME-AD faulty cycles belong to every official test split, so the normal vs abnormal comparison is NOT AVAILABLE for ME-AD.

## Screenshots

Captured from a live server with headless Chrome: `reports/figures/phase8b/` (12 page views plus results after running classification, health monitoring, anomaly detection, severity and history export).
