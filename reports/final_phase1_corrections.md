# Final Dataset Audit Corrections & Leakage-Free Stratification Protocol

**Project**: Intelligent Robot Health Monitoring and Failure Prognosis Using Machine Learning  
**Author**: Multidisciplinary Autonomous Robotics & ML Engineering Team  
**Date**: November 2026  

---

## 1. Executive Re-Audit Summary

A programmatic re-verification with cryptographic hashing (SHA-256) of every $(15 \times 6)$ sensor matrix confirmed the precise structure and cross-dataset dependencies across all 463 observations in Dataset A and 589 trials in Dataset B.

### Re-Verified Observations and Dimensional Metrics:
- **LP1**: 88 observations, 90 numerical features, 4 unique classes. 0 missing values.
- **LP2**: 47 observations, 90 numerical features, 5 unique classes. 0 missing values.
- **LP3**: 47 observations, 90 numerical features, 4 unique classes. 0 missing values.
- **LP4**: 117 observations, 90 numerical features, 3 unique classes. 0 missing values.
- **LP5**: 164 observations, 90 numerical features, 5 unique classes. 0 missing values.
- **Total Physical Records in UCI Benchmark**: **463 records**.

---

## 2. Forensic Cryptographic Hash Analysis

### 2.1 Complete Sensor Identity: LP2 vs LP3
- Number of unique SHA-256 hashes in LP2: 46 (rows 44 and 45 share the same hash).
- Number of unique SHA-256 hashes in LP3: 46 (rows 44 and 45 share the same hash).
- Hash intersection between LP2 and LP3: **100% (46 out of 46 unique hashes)**.
- **Scientific Resolution**: LP2 and LP3 represent the exact same physical sensor episodes under dual semantic annotations. They must never be treated as independent training and test sets.

### 2.2 Complete Subsumption: LP4 inside LP5
- Total observations in LP4: 117.
- LP4 observations present inside LP5: **117 out of 117 (100.0%)**.
- Coarse-to-fine class decomposition:
  - LP4 `collision` (72 instances) $\to$ LP5 `bottom_collision` (26), `collision_in_part` (33), `collision_in_tool` (13).
  - LP4 `normal` (24 instances) $\to$ LP5 `normal` (24).
  - LP4 `obstruction` (21 instances) $\to$ LP5 `bottom_obstruction` (21).

### 2.3 Contradictory Labeling inside LP5
- Hash `f7a5530ec12b...` occurs twice in LP5:
  - Row 44: labeled `collision_in_tool`
  - Row 45: labeled `collision_in_part`
- **Quarantine Action**: Rows 44 and 45 have been isolated into `data/quarantine/quarantine_records.csv`. To ensure zero label ambiguity during model fitting, models can be trained without ambiguous targets or evaluated with duplicate-aware group stratification.

---

## 3. Dataset B Re-Verification
- Total planned trials: 589.
  - Toyota HSR: 445 trials (physical wrist sensor).
  - Kinova Gen3: 144 trials (joint torque estimator).
- Validation set: 101 trials, 101 labels (100% matched).
- Testing set: 151 trials, 151 labels (100% matched).
- Training set: 337 labels present; full sensor archive `training_set.tar.gz` is absent from disk. Only 2 sample training trials exist in `sample_training_set.tar.gz`.
- **Trial ID Namespace Scoping**: Trial IDs are local (`trial0042` exists in train, val, and test). All processing must prefix trial keys with partition name (`<split>/trialXXXX`).

---

## 4. Formal Leakage-Free Stratification Protocol

To prevent optimistic bias:
1. **Never use standard random K-Fold CV**: Sensor duplicates across rows must be grouped into the same fold via `StratifiedGroupKFold(n_splits=5)` using the SHA-256 `group_id`.
2. **Never train on LP4 and test on LP5** or vice versa without strict exclusion of the 117 shared sensor profiles.
3. **Never touch Handover validation or test sets for model training or tuning**.
