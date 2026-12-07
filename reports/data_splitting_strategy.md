# Data Splitting Strategy & Leakage-Free Validation Architecture

**Project**: Intelligent Robot Health Monitoring and Failure Prognosis Using Machine Learning  
**Phase**: Phase 2/3 — Evaluation Methodology & Leakage Prevention  
**Auditor**: Multidisciplinary Autonomous Robotics & ML Engineering Team  
**Date**: November 2026  

---

## 1. Why Standard Random Splitting Fails on Robotics Sensor Benchmarks

In standard machine learning benchmarks, instances are assumed to be Independent and Identically Distributed (i.i.d.). On robot sensor benchmarks, this assumption collapses:
1. **Repeated Physical Execution Episodes**: Robots repeating consecutive assembly motions generate near-identical dynamic load traces.
2. **Identical Sensor Matrices with Divergent Labels**: In LP5, row 44 and row 45 share identical physical force/torque readings.
3. **Cross-Task Overlap**: As discovered in our audit, LP2 and LP3 share 100% identical sensor profiles, while 100% of LP4 records are replicated inside LP5.

If a standard `train_test_split(test_size=0.2, random_state=42)` or naive `StratifiedKFold` is applied:
- A model will memorize training sensor sequences and predict identical test sequences with artificially inflated $>98\%$ accuracy.
- When deployed onto real robots encountering novel unmodeled contact conditions, the model collapses.

---

## 2. Leakage-Free Stratified Group Splitting Protocol

To ensure uncompromising scientific rigor, we designed the `LeakageFreeSplitter` (`evaluation/cross_validation.py`):

1. **Cryptographic Group Hashing**: Every $(15 \times 6)$ sensor matrix is hashed using SHA-256 to assign a deterministic `group_id`. Identical sensor sequences are assigned to the exact same group.
2. **Stratified Group $K$-Fold ($K=5$)**:
   - `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` is used.
   - **Guaranteed Invariant**: All members of any `group_id` are strictly placed in either the training fold or the testing fold, never split across both.
   - Class balance across folds is preserved as closely as mathematically possible given group constraints.
3. **Automated Assertion Check**: The cross-validation engine executes an automated set-intersection check on every fold:
   $$\text{TrainGroups} \cap \text{TestGroups} = \emptyset$$
   If any overlap is detected, an assertion error halts execution immediately.

---

## 3. Partition Metrics by Learning Problem

| Dataset | Total Clean Samples | Sensor Groups | 5-Fold Train Size (Mean) | 5-Fold Test Size (Mean) | Group Overlap Across Folds |
|---|---|---|---|---|---|
| **LP1** | 88 | 88 | 70.4 | 17.6 | **0 (0.0%)** |
| **LP2** | 47 | 46 | 37.6 | 9.4 | **0 (0.0%)** |
| **LP3** | 47 | 46 | 37.6 | 9.4 | **0 (0.0%)** |
| **LP4** | 117 | 116 | 93.6 | 23.4 | **0 (0.0%)** |
| **LP5** | 162 (clean) | 161 | 129.6 | 32.4 | **0 (0.0%)** |

---

## 4. Cross-Dataset Splitting Directives

- **LP2 vs LP3**: Maintained strictly as separate tasks. LP2 models failure classification (failure mode cause); LP3 models part displacement severity.
- **LP4 vs LP5**: Evaluated independently. No cross-LP training and testing without isolating the 117 shared observations.
- **Handover Dataset**: Model training on validation or test sets is strictly prohibited. External generalization is evaluated by treating the official test set as an untouched final validation partition once training data is acquired.
