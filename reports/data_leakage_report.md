# Data Leakage & Experimental Reliability Audit Report

**Project**: Intelligent Robot Health Monitoring and Failure Prognosis Using Machine Learning  
**Phase**: Phase 1 — Comprehensive Dataset Audit and Research Foundation  
**Auditor**: Senior Robotics Engineer, Data Scientist & ML Researcher  

---

## 1. Executive Summary

Data leakage occurs when information from outside the training dataset is improperly used to train the machine learning model, leading to overly optimistic test performance that collapses in production. This audit conducted an exhaustive forensic check for data leakage, sample replication, identifier collisions, and temporal contamination across all files.

Five major reliability and leakage vulnerabilities were empirically discovered and documented in this audit.

---

## 2. Vulnerability 1: Complete Sensor Identity Between UCI LP2 and LP3

### Empirical Discovery
A bitwise tensor comparison across all 47 records of `lp2.data` and `lp3.data` revealed that the sensor matrices are **100% identical**:

$$\max_{i=1,\dots,47} \left| \mathbf{X}_{\text{LP2}}^{(i)} - \mathbf{X}_{\text{LP3}}^{(i)} \right| = 0.0$$

### Leakage Risk
If a researcher naively uses LP2 for model training and LP3 as an "external test set", the model will achieve near 100% test accuracy because it is being evaluated on the exact same physical sensor data seen during training.
- LP2 provides the failure mode: `front_col`, `back_col`, `right_col`, `left_col`, `normal`.
- LP3 provides the resulting physical consequence: `ok`, `slightly_moved`, `moved`, `lost`.

### Protocol Directive
LP2 and LP3 must be treated as a single physical dataset with **multi-label annotations**, never as independent evaluation partitions.

---

## 3. Vulnerability 2: Subsumption and Re-annotation of LP4 and LP2 Inside LP5

### Empirical Discovery
Cross-dataset sensor hashing revealed extensive cross-file duplication:
1. **LP4 inside LP5**: Every single one of the 117 records in `lp4.data` is present verbatim inside `lp5.data`.
   - In LP4, records are labeled with coarse classes: `collision` (72), `normal` (24), `obstruction` (21).
   - In LP5, those exact same 72 collision records are split into `bottom_collision` (26), `collision_in_part` (33), and `collision_in_tool` (13).
2. **LP2 inside LP5**: 46 of the 47 records from `lp2.data` are also present inside `lp5.data`.

### Leakage Risk
Any pooled dataset combining LP1–LP5 that applies random $k$-fold cross-validation will suffer from **severe train-test leakage**: an observation in the test fold will have identical sensor duplicates in the training fold under an alias label.

### Protocol Directive
Models evaluated on LP1, LP2, LP3, LP4, or LP5 must either be benchmarked **independently per task**, or de-duplicated using strict global sensor hashing before pooling.

---

## 4. Vulnerability 3: Internal Duplicates and Contradictory Supervision in LP5

### Empirical Discovery
Inside `lp5.data`:
- Rows 71 and 91 are exact duplicate sensor sequences, both labeled `collision_in_part`.
- **Contradictory Labeling**: Rows 44 and 45 possess identical sensor sequences, but row 44 is labeled `collision_in_tool` while row 45 is labeled `collision_in_part`.

### Reliability Impact
Two identical physical wrench measurements having different target labels creates an irreducible Bayes error rate and will penalize models predicting either class correctly.

### Protocol Directive
Row 44 and 45 must be isolated and flagged as label ambiguity; evaluation splits must keep duplicate pairs in the same fold.

---

## 5. Vulnerability 4: Trial ID Namespace Collision Across Handover Partitions

### Empirical Discovery
In the Handover Failure Detection Dataset, trial identifiers are **scoped locally within each split**:
- `training_labels/trial0042.json`: Kinova Gen3, `robot to human handover`, Outcome = 2 (`no grasp`)
- `val_labels/trial0042.json`: Toyota HSR, `robot to human handover`, Outcome = 3 (`drop`)
- `test_labels/trial0042.json`: Toyota HSR, `robot to human handover`, Outcome = 1 (`no approach`)

### Leakage Risk
If trial filenames are parsed into a global dictionary without prepending the split partition name, metadata and labels from test or validation trials will overwrite training labels, causing severe feature-label misalignment.

### Protocol Directive
All trial records must be uniquely addressed using hierarchical keys: `<split>/<trial_id>` (e.g., `test/trial0042`).

---

## 6. Vulnerability 5: Temporal Look-Ahead and Prediction Window Reliability

### Empirical Discovery
1. **Dataset A (UCI)**: All 15 time steps occur **after** failure detection has already triggered.
   - Using $t_1 \dots t_{15}$ to "predict" future failure is scientifically fraudulent; it is strictly **post-failure classification and diagnosis**.
2. **Dataset B (Handover)**: Contains full pre-failure trajectory from idle, approach, through interact to retract.
   - When training a failure anticipation or early detection model, features from the `retract` or `post-idle` phases must **never** be available to the model at time $t_{\text{interact}}$. Using future frames constitutes temporal look-ahead leakage.

---

## 7. Recommended Reliable Splitting Strategies

To guarantee zero data leakage in Phase 2 and subsequent phases:

```mermaid
flowchart TD
    A["Raw Dataset Ingestion"] --> B{"Dataset Choice"}
    
    B -->|"UCI LP1-LP5"| C["Isolated Task Evaluation"]
    C --> C1["Stratified Group K-Fold (k=5)"]
    C1 --> C2["Group by Sensor Hash: Duplicates Kept in Same Fold"]
    
    B -->|"Handover Dataset"| D["Subject-Disjoint Partitioning"]
    D --> D1["Official Benchmark Splits: Train / Val / Test"]
    D1 --> D2["Prefix All Trial IDs with Split Name"]
    D2 --> D3["Zero Temporal Look-Ahead: Mask Future Frames"]
```

1. **For UCI LP Benchmark**:
   - Evaluate LP1 through LP5 independently.
   - Use **Stratified 5-Fold Cross-Validation** with duplicate grouping (identical sensor hashes assigned to the same fold).
   - Never train on LP4 and test on LP5 without isolating the 117 shared instances.

2. **For Handover Benchmark**:
   - Strictly follow the official subject-disjoint partitions created by the dataset authors (training subjects $\ne$ validation subjects $\ne$ test subjects).
   - Never use validation or test partitions for model training.
   - Enforce causal masking: at time $t$, feature extraction may only consume $t' \le t$.
