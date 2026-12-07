# Independent Validation Results

## Classification: unbiased nested cross-validation

Five repeats of 5-fold outer cross-validation with 3-fold inner selection, using overlap-aware groups. Values are pooled held-out predictions averaged across repeats. Intervals are group-level bootstrap 95% intervals.

| Task | Records | Independent groups | Accuracy | Precision (macro) | Recall (macro) | Macro F1 | Macro F1 95% CI | Weighted F1 | Balanced accuracy | Balanced accuracy 95% CI | ROC-AUC (OvR macro) | Most-frequent baseline macro F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LP1 | 88 | 81 | 0.968 | 0.966 | 0.970 | 0.968 | 0.924 to 0.998 | 0.968 | 0.970 | 0.928 to 0.998 | 0.998 | 0.139 |
| LP2 | 47 | 43 | 0.609 | 0.508 | 0.485 | 0.486 | 0.343 to 0.576 | 0.601 | 0.485 | 0.355 to 0.597 | 0.819 | 0.119 |
| LP3 | 47 | 43 | 0.753 | 0.694 | 0.661 | 0.667 | 0.494 to 0.778 | 0.744 | 0.661 | 0.503 to 0.790 | 0.922 | 0.149 |
| LP4 | 117 | 93 | 0.956 | 0.951 | 0.945 | 0.948 | 0.900 to 0.982 | 0.955 | 0.945 | 0.904 to 0.983 | 0.978 | 0.254 |
| LP5 | 162 | 135 | 0.738 | 0.737 | 0.731 | 0.733 | 0.684 to 0.772 | 0.735 | 0.731 | 0.684 to 0.773 | 0.929 | 0.088 |

Fold-level results are in `reports/nested_cv_results.csv`. Confusion matrices are in `reports/figures/phase5_nested_confusion_matrices.png`.

## Comparison with the original results

| Task | Original best configuration | Original reported macro F1 | Nested, exact-hash groups | Nested, overlap groups | Original minus nested (overlap) | Exact-hash minus overlap |
|---|---|---|---|---|---|---|
| LP1 | Random_Forest / Exp_C_Physics_13 | 0.964 | 0.954 | 0.969 | -0.004 | -0.015 |
| LP2 | Support_Vector_Machine / Exp_D_Combined_122 | 0.485 | 0.428 | 0.432 | 0.053 | -0.004 |
| LP3 | Random_Forest / Exp_D_Combined_122 | 0.742 | 0.624 | 0.654 | 0.088 | -0.030 |
| LP4 | Extra_Trees / Exp_B_Statistical_90 | 0.960 | 0.947 | 0.947 | 0.013 | -0.000 |
| LP5 | Extra_Trees / Exp_A_Raw_90 | 0.741 | 0.696 | 0.723 | 0.019 | -0.026 |

Original scores came from selecting the best of 32 configurations using the same folds that were reported. The nested estimate is lower for LP2, LP3, LP4 and LP5, and about equal for LP1. Differences between the two grouping methods are within fold-to-fold variation.

## Anomaly detection: pre-specified configuration

Isolation Forest on the 122 corrected features, trained on normal training records only. The threshold is the 95th percentile of out-of-fold scores from normal training records. This configuration was fixed before the results were reviewed.

| Task | Normal / failure records | Precision | Recall | F1 | Specificity | False positive rate | FPR 95% CI | False negative rate | Recall 95% CI | ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| LP1 | 21 / 67 | 0.988 | 0.994 | 0.991 | 0.962 | 0.038 | 0.000 to 0.094 | 0.006 | 0.983 to 1.000 | 1.000 |
| LP2 | 20 / 27 | 0.942 | 0.919 | 0.928 | 0.920 | 0.080 | 0.000 to 0.200 | 0.081 | 0.838 to 0.983 | 0.990 |
| LP4 | 24 / 93 | 0.981 | 0.978 | 0.980 | 0.925 | 0.075 | 0.000 to 0.270 | 0.022 | 0.951 to 1.000 | 0.998 |
| LP5 | 44 / 118 | 0.980 | 0.829 | 0.898 | 0.955 | 0.045 | 0.000 to 0.125 | 0.171 | 0.770 to 0.887 | 0.984 |

### Original results reproduced

| Task | Detector | Recall (rerun) | Recall (reported) | FPR (rerun) | FPR (reported) | ROC-AUC (rerun) | ROC-AUC (reported) | Reproduced |
|---|---|---|---|---|---|---|---|---|
| LP1 | Isolation_Forest | 0.9846 | 0.9846 | 0.0400 | 0.0400 | 1.0000 | 1.0000 | Yes |
| LP1 | One_Class_SVM | 1.0000 | 1.0000 | 0.9100 | 0.9100 | 1.0000 | 1.0000 | Yes |
| LP4 | Isolation_Forest | 0.9895 | 0.9895 | 0.0800 | 0.0800 | 1.0000 | 1.0000 | Yes |
| LP4 | One_Class_SVM | 1.0000 | 1.0000 | 0.8800 | 0.8800 | 1.0000 | 1.0000 | Yes |
| LP5 | Isolation_Forest | 0.9489 | 0.9489 | 0.0667 | 0.0667 | 0.9878 | 0.9878 | Yes |
| LP5 | One_Class_SVM | 1.0000 | 1.0000 | 0.6639 | 0.6639 | 0.9906 | 0.9906 | Yes |

### Why the ROC-AUC is so high

The high ROC-AUC values reproduce under stricter grouping, so they are not a calculation error. The task is easy in this dataset:

| Task | Features with separation AUC of at least 0.95 | Strongest single feature | Its separation AUC | Normal records | Contiguous file blocks holding normal records |
|---|---|---|---|---|---|
| LP1 | 45 | Fx_rms | 1.000 | 21 | 4 |
| LP2 | 29 | lateral_force_mean | 1.000 | 20 | 1 |
| LP4 | 43 | Tx_std | 0.999 | 24 | 1 |
| LP5 | 11 | Ty_std | 0.968 | 44 | 2 |

Normal records also cluster in a few contiguous blocks of each file. The dataset has no session identifiers, so a recording-session effect cannot be ruled out. These values show separation within this dataset and do not establish field performance.

### Why One-Class SVM produced extreme false positives

| Task | ROC-AUC | FPR, default boundary | Recall, default boundary | FPR, normal-calibrated threshold | Recall, normal-calibrated threshold |
|---|---|---|---|---|---|
| LP1 | 1.000 | 0.886 | 1.000 | 0.190 | 1.000 |
| LP2 | 0.984 | 0.870 | 1.000 | 0.150 | 1.000 |
| LP4 | 1.000 | 0.933 | 1.000 | 0.042 | 1.000 |
| LP5 | 0.991 | 0.741 | 1.000 | 0.059 | 0.968 |

The ranking is strong, but the default decision boundary is unusable. With roughly 16 to 35 normal training records and 122 features, most training records become support vectors and the boundary wraps tightly around them. Held-out normal records lie farther from their nearest training neighbours, so most fall outside it.

| Task | Training normals flagged | Held-out normals flagged | Support-vector fraction | Nearest-neighbour distance, training | Nearest-neighbour distance, held-out |
|---|---|---|---|---|---|
| LP1 | 0.428 | 0.920 | 0.810 | 9.702 | 13.030 |
| LP2 | 0.487 | 0.900 | 0.850 | 8.427 | 12.904 |
| LP4 | 0.332 | 0.950 | 0.791 | 9.461 | 11.443 |
| LP5 | 0.296 | 0.722 | 0.603 | 6.470 | 7.126 |

| Task | Held-out normals flagged, gamma x0.01 | gamma x0.1 | gamma x1 (default) |
|---|---|---|---|
| LP1 | 0.390 | 0.390 | 0.920 |
| LP2 | 0.200 | 0.250 | 0.900 |
| LP4 | 0.670 | 0.720 | 0.950 |
| LP5 | 0.339 | 0.383 | 0.722 |

The gamma comparison is diagnostic only and was not used to choose a model. The default-boundary One-Class SVM is not a practical monitor.

## Explainability

Permutation importance was measured on held-out group folds for every task. Importance shows what a fitted model depends on. It does not show that a feature causes a failure. Correlated features share importance, so a low value does not mean a signal is uninformative.

| Task | Algorithm | Representation | Top held-out feature | Drop in macro F1 | SHAP status |
|---|---|---|---|---|---|
| LP1 | Extra_Trees | combined_122 | Fz_median | 0.011 | TreeSHAP on training records of the final model (descriptive). |
| LP2 | Gradient_Boosting | combined_122 | lateral_force_mean | 0.160 | NOT EVALUATED: TreeSHAP is not applied to GradientBoostingClassifier in this project. |
| LP3 | Gradient_Boosting | combined_122 | lateral_force_mean | 0.144 | NOT EVALUATED: TreeSHAP is not applied to GradientBoostingClassifier in this project. |
| LP4 | Extra_Trees | statistical_90 | Fz_p2p | 0.010 | TreeSHAP on training records of the final model (descriptive). |
| LP5 | Random_Forest | combined_122 | Fy_diff_mean | 0.022 | TreeSHAP on training records of the final model (descriptive). |

Feature importance tables and class comparisons are in `reports/phase5_artifacts/explainability/`. Plots are `reports/figures/phase5_global_feature_importance.png` and `reports/figures/phase5_class_feature_comparison.png`.

## Severity and features

See `reports/severity_reanalysis.md` and `reports/feature_formula_audit.md`.
