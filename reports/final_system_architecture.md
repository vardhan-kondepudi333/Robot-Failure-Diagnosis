# Final System Architecture

## Prediction flow

```text
90 sensor values + LP task + optional metadata
        |
Input validation (shape, missing values, numeric type, task, category)
        |
Corrected feature extraction
        |
  +-----+----------------+----------------------+
  |                      |                      |
Task classifier    Isolation Forest      Experimental severity index
  |                      |                      |
  +-----------+----------+----------------------+
              |
Occlusion-based local explanation
              |
Health report: status, category, confidence, anomaly, severity, features, model ID
```

## Components

| Stage | Module |
|---|---|
| Dataset validation and loading | `preprocessing/uci_loader.py`, `preprocessing/phase5_dataset.py` |
| Cleaning and quarantine | `preprocessing/data_cleaner.py` |
| Overlap-aware grouping | `preprocessing/grouping.py` |
| Feature extraction | `feature_engineering/corrected_features.py` |
| Feature audit | `feature_engineering/feature_audit.py` |
| Candidate pipelines, scaling, feature selection, tuning grids | `models/model_selection.py` |
| Nested evaluation | `evaluation/nested_cross_validation.py`, `evaluation/phase5_aggregate.py` |
| Leakage audit | `evaluation/leakage_audit.py` |
| Final fitting and persistence | `models/final_model_selection.py` |
| Anomaly validation | `anomaly_detection/validated_anomaly.py` |
| Severity index | `severity_estimation/severity_index.py`, `severity_estimation/severity_reanalysis.py` |
| Explainability | `explainable_ai/phase5_explainability.py`, `explainable_ai/local_explanation.py` |
| Prediction engine | `health_monitoring/prediction_engine.py`, `health_monitoring/robot_health.py` |
| Command line | `main.py` |

## Status rules

| Classifier | Anomaly detector | Execution status |
|---|---|---|
| Failure category | Anomalous | ABNORMAL |
| Normal category | Within threshold | NORMAL |
| The two disagree | | REVIEW REQUIRED |

Invalid requests return a `REJECTED` report with no prediction. LP tasks stay separate. The system is software-only and needs no ROS or robot hardware.

## Commands

```bash
python main.py demo --task LP1
python main.py predict --task LP4 --input window.csv
python main.py pipeline
python -m pytest tests -v
```
