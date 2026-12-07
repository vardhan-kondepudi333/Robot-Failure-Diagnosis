# Unsupervised Anomaly Detection & Baseline Evaluation Report

**Project**: Intelligent Robot Health Monitoring and Failure Prognosis Using Machine Learning  
**Phase**: Phase 4 — Stage-1 Anomaly Detection Gating  

## 1. Executive Summary

Unsupervised Stage-1 anomaly detection models were trained **exclusively on nominal (normal) execution data** in the training fold, and evaluated on held-out test folds containing both normal and failure instances.

### Anomaly Detection Benchmark Results

| Dataset | Model | Nominal Train Pool | Anomaly Test Pool | Mean Precision | Mean Recall | Mean FPR | Mean FNR | Mean ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| LP1 | Isolation_Forest | 21 | 67 | 0.9857 | 0.9846 | 0.0400 | 0.0154 | **1.0000** |
| LP1 | One_Class_SVM | 21 | 67 | 0.7795 | 1.0000 | 0.9100 | 0.0000 | **1.0000** |
| LP4 | Isolation_Forest | 24 | 93 | 0.9810 | 0.9895 | 0.0800 | 0.0105 | **1.0000** |
| LP4 | One_Class_SVM | 24 | 93 | 0.8184 | 1.0000 | 0.8800 | 0.0000 | **1.0000** |
| LP5 | Isolation_Forest | 44 | 118 | 0.9763 | 0.9489 | 0.0667 | 0.0511 | **0.9878** |
| LP5 | One_Class_SVM | 44 | 118 | 0.8039 | 1.0000 | 0.6639 | 0.0000 | **0.9906** |

## 2. Mathematical Distinction: Anomaly Score vs Failure Probability

- **Anomaly Score ($s_{\text{anom}} \in [0, \infty)$)**: Measures geometric deviance from the nominal manifold in feature space (e.g. Mahalanobis distance or forest path length). An anomaly score simply states that a wrench pattern looks unfamiliar; it does not indicate the likelihood of impending failure.
- **Failure Probability ($P(\text{Failure} \mid \mathbf{x}) \in [0, 1]$)**: Requires calibrated time-series supervision preceding failure events.
- **Post-Failure Limitation**: Because UCI observations were acquired after failure detection, these anomaly detectors function as post-hoc binary anomaly classifiers. They do not constitute pre-failure early warning alarms.
