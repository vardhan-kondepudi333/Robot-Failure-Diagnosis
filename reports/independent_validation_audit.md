# Independent Validation Audit

## Conclusions

1. Macro F1 is lower than originally reported for LP2, LP3, LP4 and LP5 once selection bias is removed. LP1 is about the same.
2. LP1 and LP4 classify well. LP5 is moderate, LP3 is weak and uncertain, and LP2 is poor.
3. Exact-hash grouping leaked overlapping windows, although correcting it did not measurably lower scores.
4. Anomaly ranking is strong within this dataset. False positive rates are uncertain because there are few normal records.
5. The severity output is an experimental index and is not a physical severity measure.
6. No result here supports failure prediction, remaining useful life or cross-robot generalisation.

## Unbiased performance

| Task | Macro F1 | Macro F1 95% CI | Balanced accuracy | Balanced accuracy 95% CI | Accuracy |
|---|---|---|---|---|---|
| LP1 | 0.968 | 0.924 to 0.998 | 0.970 | 0.928 to 0.998 | 0.968 |
| LP2 | 0.486 | 0.343 to 0.576 | 0.485 | 0.355 to 0.597 | 0.609 |
| LP3 | 0.667 | 0.494 to 0.778 | 0.661 | 0.503 to 0.790 | 0.753 |
| LP4 | 0.948 | 0.900 to 0.982 | 0.945 | 0.904 to 0.983 | 0.956 |
| LP5 | 0.733 | 0.684 to 0.772 | 0.731 | 0.684 to 0.773 | 0.738 |

## Methodological changes

| Area | Original | Corrected | Reason |
|---|---|---|---|
| Performance estimate | Best score from the selection folds | Repeated nested CV (5x5 outer, 3 inner) | Removes selection bias |
| Search space | 32 fixed configurations | 147 candidates with tuning and optional feature selection | Tuning happens inside training folds |
| Groups | Exact sensor hash | Connected components of overlapping records | Prevents shared samples crossing splits |
| Macro metrics | Per fold | Pooled held-out predictions, with fold values also saved | Handles classes absent from a fold |
| Uncertainty | Fold SD | Group-level bootstrap intervals | Respects dependent records |
| Anomaly threshold | Model default | Out-of-fold quantile of normal training scores | Uses no failure or test labels |
| Severity | Physical Severity Index with fixed tiers | Experimental index relative to normal records | No physical calibration exists |
| Features | Original 122 | 8 features changed value and 12 were renamed | Formula and naming defects |

## Evidence

- Leakage: `reports/leakage_audit.md`
- Metrics: `reports/independent_validation_results.md`
- Severity: `reports/severity_reanalysis.md`
- Features: `reports/feature_formula_audit.md`
- Models: `reports/final_model_selection.md`
- Tests: `reports/phase5_test_output.txt` (178 passed, 1 warning)
