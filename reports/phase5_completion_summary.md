# Phase 5 Completion Summary

## Outcome

Phase 5 is complete for the UCI Robot Execution Failures data. The system now validates input, classifies the failure category, scores anomaly and experimental severity, explains each prediction and rejects invalid input. Handover model training remains blocked by the missing training archive.

## Independently validated classification

| Task | Accuracy | Macro F1 | Macro F1 95% CI | Balanced accuracy | ROC-AUC (OvR macro) |
|---|---|---|---|---|---|
| LP1 | 0.968 | 0.968 | 0.924 to 0.998 | 0.970 | 0.998 |
| LP2 | 0.609 | 0.486 | 0.343 to 0.576 | 0.485 | 0.819 |
| LP3 | 0.753 | 0.667 | 0.494 to 0.778 | 0.661 | 0.922 |
| LP4 | 0.956 | 0.948 | 0.900 to 0.982 | 0.945 | 0.978 |
| LP5 | 0.738 | 0.733 | 0.684 to 0.772 | 0.731 | 0.929 |

## Selected models

| Task | Algorithm | Feature representation | Nested macro F1 (use this) |
|---|---|---|---|
| LP1 | Extra_Trees | combined_122 | 0.968 |
| LP2 | Gradient_Boosting | combined_122 | 0.486 |
| LP3 | Gradient_Boosting | combined_122 | 0.667 |
| LP4 | Extra_Trees | statistical_90 | 0.948 |
| LP5 | Random_Forest | combined_122 | 0.733 |

## Anomaly detection

| Task | Precision | Recall | False positive rate | FPR 95% CI | ROC-AUC |
|---|---|---|---|---|---|
| LP1 | 0.988 | 0.994 | 0.038 | 0.000 to 0.094 | 1.000 |
| LP2 | 0.942 | 0.919 | 0.080 | 0.000 to 0.200 | 0.990 |
| LP4 | 0.981 | 0.978 | 0.075 | 0.000 to 0.270 | 0.998 |
| LP5 | 0.980 | 0.829 | 0.045 | 0.000 to 0.125 | 0.984 |

## Tests

Actual result of the saved run: **178 passed, 1 warning**. Full output is in `reports/phase5_test_output.txt`.

## Remaining limitations

- The datasets are small, and some classes have very few records.
- UCI windows are recorded after failure detection, so the system diagnoses failures and does not predict them.
- Remaining useful life cannot be estimated from these data.
- Sensor values are uncalibrated counts.
- Results are from one robot setup. Cross-robot generalisation has not been demonstrated.
- Prediction confidence is not calibrated.

## Recommended next phase

Obtain `training_set.tar.gz`, verify it against the 335 missing training trials, then build a Handover pipeline that trains only on the training split, tunes on validation data and uses the test split once at the end.
