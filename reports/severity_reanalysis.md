# Experimental Abnormality Severity Index Reanalysis

## Result

The data do not support calling this a physical severity measure, so the output is renamed the **Experimental Abnormality Severity Index**. It separates normal from abnormal windows, but the claim of strictly monotonic scaling across LP3 categories is withdrawn.

The index combines peak resultant force, summed squared resultant force and peak resultant torque, all in uncalibrated counts. Its baselines (60, 50000, 15), weights (0.4, 0.3, 0.3) and tier cut-offs have no documented derivation and no calibration against physical damage.

## LP3 recalculated from the records

| Class | Records | Independent groups | Mean | SD | Median | Q1 | Q3 | IQR | Mean 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| ok | 20 | 20 | 1.92 | 0.32 | 1.89 | 1.83 | 1.99 | 0.17 | 1.79 to 2.07 |
| slightly_moved | 9 | 8 | 3.94 | 2.42 | 3.08 | 2.47 | 3.98 | 1.51 | 2.71 to 5.75 |
| moved | 15 | 12 | 7.72 | 5.39 | 6.61 | 3.85 | 8.81 | 4.96 | 4.93 to 11.00 |
| lost | 3 | 3 | 7.47 | 1.66 | 7.99 | 6.80 | 8.39 | 1.59 | 5.61 to 8.80 |

The original report's text said the means were 1.01, 2.44, 3.64 and 6.92. Those values were hard-coded in `severity_estimation/evaluate_severity.py` and contradicted the table in the same report.

## Why `lost` has a lower mean than `moved`

The record-level mean for `moved` is 7.72 and for `lost` is 7.47. This has three causes:

- `lost` has only 3 records, with values 5.61, 7.99, 8.80.
- `moved` is strongly right-skewed. Its highest values are 21.43, 14.53, 14.53, 9.35, from records LP3_021, LP3_033, LP3_034, LP3_023. Without its single highest record, its mean falls to 6.74, below `lost`.
- The medians run the other way: 6.61 for `moved` and 7.99 for `lost`.

The group-level difference (`lost` minus `moved`) is -0.33, with a 95% bootstrap interval of -4.26 to 2.80. The data cannot establish which class has the higher mean.

The torque term contributes about 76% of the index for `moved` and 75% for `lost`, so the index mostly reflects peak torque counts in LP3.

## Ordinal evidence

These tests use 43 independent overlap groups, with the assumed order `ok` < `slightly_moved` < `moved` < `lost`. That order describes part position. It is not a measured damage scale.

| Test | Result |
|---|---|
| Spearman rank correlation, all classes | 0.854 (95% CI 0.773 to 0.896; permutation p = 0.00005) |
| Kendall tau-b | 0.700 |
| Jonckheere-Terpstra trend test | J = 569; permutation p = 0.0002 |
| Spearman, displaced classes only (23 groups) | 0.451; permutation p = 0.0148 |
| Group means strictly increasing | No |
| Group medians strictly increasing | Yes |
| Bootstrap probability that means are strictly increasing | 0.427 |

There is a positive overall trend, driven mostly by `ok` against the displaced classes. Within the displaced classes the trend is weaker.

| Lower class | Higher class | Groups (lower) | Groups (higher) | One-sided p | Holm-adjusted p | Cliff's delta |
|---|---|---|---|---|---|---|
| ok | moved | 20 | 12 | 0.0000 | 0.0000 | 0.9917 |
| ok | slightly_moved | 20 | 8 | 0.0000 | 0.0000 | 0.9500 |
| ok | lost | 20 | 3 | 0.0006 | 0.0023 | 1.0000 |
| slightly_moved | moved | 8 | 12 | 0.0287 | 0.0861 | 0.5208 |
| slightly_moved | lost | 8 | 3 | 0.0667 | 0.1333 | 0.6667 |
| moved | lost | 12 | 3 | 0.3670 | 0.3670 | 0.1667 |

## Sensitivity to the arbitrary constants

Across 2000 random combinations of weights and baselines (each baseline scaled by 0.5 to 2), Spearman correlation stayed between 0.852 and 0.862 (5th to 95th percentile). Means were strictly increasing in only 5.1% of combinations.

## Stability across tasks and thresholds

| Task | Normal median | Normal 95th percentile | Non-normal median | AUC, normal vs non-normal | Normal records in original Tier 0 | Non-normal records above normal 95th percentile |
|---|---|---|---|---|---|---|
| LP1 | 1.044 | 1.142 | 10.602 | 0.972 | 1.000 | 0.970 |
| LP2 | 1.894 | 2.314 | 4.534 | 0.987 | 0.000 | 0.963 |
| LP3 | 1.894 | 2.314 | 4.534 | 0.987 | 0.000 | 0.963 |
| LP4 | 0.430 | 0.524 | 2.961 | 0.979 | 1.000 | 0.957 |
| LP5 | 0.518 | 2.105 | 3.785 | 0.869 | 0.545 | 0.720 |

The original tiers are not justified. The share of normal records placed in "Tier 0: Nominal Execution" ranges from 0% to 100% across tasks, and normal medians differ between tasks. The engine therefore reports the index with its percentile against that task's own normal records, and it does not use the original tier names.

## All classes

| Task | Class | Records | Mean | SD | Median | IQR |
|---|---|---|---|---|---|---|
| LP1 | collision | 17 | 5.51 | 4.27 | 5.34 | 4.35 |
| LP1 | fr_collision | 16 | 3.04 | 3.37 | 1.58 | 2.09 |
| LP1 | normal | 21 | 1.04 | 0.08 | 1.04 | 0.06 |
| LP1 | obstruction | 34 | 47.49 | 35.18 | 34.55 | 44.07 |
| LP2 | back_col | 7 | 5.73 | 3.08 | 7.51 | 5.75 |
| LP2 | front_col | 6 | 8.13 | 6.74 | 6.11 | 3.28 |
| LP2 | left_col | 9 | 4.31 | 2.22 | 3.98 | 1.60 |
| LP2 | normal | 20 | 1.92 | 0.32 | 1.89 | 0.17 |
| LP2 | right_col | 5 | 9.18 | 5.47 | 9.65 | 10.77 |
| LP3 | lost | 3 | 7.47 | 1.66 | 7.99 | 1.59 |
| LP3 | moved | 15 | 7.72 | 5.39 | 6.61 | 4.96 |
| LP3 | ok | 20 | 1.92 | 0.32 | 1.89 | 0.17 |
| LP3 | slightly_moved | 9 | 3.94 | 2.42 | 3.08 | 1.51 |
| LP4 | collision | 72 | 4.93 | 8.00 | 2.24 | 4.01 |
| LP4 | normal | 24 | 0.41 | 0.09 | 0.43 | 0.09 |
| LP4 | obstruction | 21 | 212.12 | 157.11 | 191.37 | 167.25 |
| LP5 | bottom_collision | 26 | 8.31 | 11.73 | 2.71 | 8.69 |
| LP5 | bottom_obstruction | 21 | 212.12 | 157.11 | 191.37 | 167.25 |
| LP5 | collision_in_part | 46 | 4.05 | 4.18 | 3.08 | 3.75 |
| LP5 | collision_in_tool | 25 | 4.86 | 4.88 | 3.08 | 4.23 |
| LP5 | normal | 44 | 1.10 | 0.79 | 0.52 | 1.46 |

## Permitted interpretation

The index may be described as an experimental, task-relative indicator of abnormal force and torque signal magnitude. It must not be described as physical damage, force in newtons, kinetic energy, remaining useful life or failure probability.
