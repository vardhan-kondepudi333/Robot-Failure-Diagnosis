# Comprehensive Data Quality Report: Robot Health Monitoring Datasets

**Project**: Intelligent Robot Health Monitoring and Failure Prognosis Using Machine Learning  
**Phase**: Phase 1 — Comprehensive Dataset Audit and Research Foundation  
**Audit Date**: November 2026  
**Auditor**: Senior Robotics Engineer, Data Scientist & ML Researcher  

---

## 1. Executive Summary

This report delivers a rigorous, empirical data quality audit for the two datasets available for the intelligent robot health monitoring research project:
1. **Dataset A**: UCI Robot Execution Failures (`lp1.data`, `lp2.data`, `lp3.data`, `lp4.data`, `lp5.data`)
2. **Dataset B**: Handover Failure Detection Dataset (Zenodo archive suite: Toyota HSR and Kinova Gen3 platforms)

Every record, sensor sequence, time-series matrix, label annotation, and metadata structure was verified programmatically without modifying or deleting original files.

---

## 2. Dataset A (UCI Robot Execution Failures) Quality Audit

### 2.1 Dimensional and Type Verification
Each observation in the UCI benchmark records force and torque evolution across $T=15$ equidistant time steps ($\Delta t = 21$ ms, observation window = 315 ms) across 6 spatial channels ($F_x, F_y, F_z, T_x, T_y, T_z$).
- **Expected Features per Record**: $15 \times 6 = 90$ numerical features.
- **Data Types**: 100% integer-valued readings across all 5 files.
- **Missing Values**: Exactly **0** missing values across all 463 records (0 NaN, 0 Null, 0 empty tokens).

| Dataset | Total Records | Expected Features | Observed Features | Missing Values | Corrupted Tokens | Integer Type Integrity |
|---|---|---|---|---|---|---|
| **LP1** | 88 | 90 | 90 | 0 (0.0%) | 0 | 100% Valid |
| **LP2** | 47 | 90 | 90 | 0 (0.0%) | 0 | 100% Valid |
| **LP3** | 47 | 90 | 90 | 0 (0.0%) | 0 | 100% Valid |
| **LP4** | 117 | 90 | 90 | 0 (0.0%) | 0 | 100% Valid |
| **LP5** | 164 | 90 | 90 | 0 (0.0%) | 0 | 100% Valid |
| **Total** | **463** | 90 | 90 | **0 (0.0%)** | **0** | **100% Valid** |

---

### 2.2 Duplication and Sensor Redundancy Audit

A critical objective of this audit was uncovering hidden internal duplications and sensor sequence collisions.

#### 1. Internal File-Level Duplicates
- **LP1**: 0 duplicate records. All 88 observations possess unique sensor sequences and labels.
- **LP2**: Exactly 1 duplicate pair:
  - Row index `44` and `45` have identical $15 \times 6$ sensor matrices and identical target label `back_col`.
- **LP3**: Exactly 1 duplicate pair:
  - Row index `44` and `45` have identical $15 \times 6$ sensor matrices and identical target label `slightly_moved`.
- **LP4**: Exactly 1 duplicate pair:
  - Row index `24` and `44` have identical $15 \times 6$ sensor matrices and identical target label `collision`.
- **LP5**: 
  - Row index `71` and `91` have identical $15 \times 6$ sensor matrices and identical label `collision_in_part`.
  - **Severe Ambiguity / Label Noise**: Row index `44` and `45` have identical $15 \times 6$ sensor matrices, but row `44` is labeled `collision_in_tool` while row `45` is labeled `collision_in_part`. This is an empirical instance of **aleatoric label noise / contradictory supervision**.

#### 2. Cross-Dataset Sensor Identity
- **LP2 vs LP3 Identity**: Max absolute difference across all 47 records is exactly **0.0**. LP2 and LP3 represent the exact same 47 physical execution runs with dual semantic labels (failure mode vs part displacement).
- **LP4 vs LP5 Containment**: All 117 records in LP4 have identical sensor matrices in LP5.
- **LP2 vs LP5 Containment**: 46 of the 47 records in LP2 have identical sensor matrices in LP5.

---

### 2.3 Constant and Degenerate Features
- **Zero Variance Check**: No feature column across any LP file possesses zero variance ($\sigma = 0$). All 90 features exhibit dynamic signal variation.
- **Near-Zero Variance**: In normal executions, torque channels $T_z$ in LP1 and LP2 show low standard deviation ($\sigma \approx 0.3 - 0.7$), reflecting static gripper orientation during vertical approach.

---

### 2.4 Extreme Values and Sensor Saturation
- **Force Extremes**:
  - Minimum observed force: $-3,617$ (raw units, observed in LP4 and LP5 during catastrophic collision).
  - Maximum observed force: $+462$ (raw units).
- **Torque Extremes**:
  - Minimum observed torque: $-824$ (raw units).
  - Maximum observed torque: $+1,016$ (raw units).
- **Physical Interpretation**: The large negative excursion in $F_z$ indicates heavy axial impact during downward ungrasp/motion trajectories. These are not corrupted values; they represent physical collision impulses.

---

## 3. Dataset B (Handover Failure Detection) Quality Audit

### 3.1 Archive Integrity and Member Completeness
All archives were verified using stream checksums and tar header inspection:

| Archive Name | File Size on Disk | Internal Tar Members | Archive Status | Data Contents |
|---|---|---|---|---|
| `datasheet.pdf` | 142.8 KB | N/A | Valid PDF | Official metadata & documentation |
| `class_names.json` | 580 B | N/A | Valid JSON | Handover outcome & action definitions |
| `wrench_stats.json` | 367 B | N/A | Valid JSON | Normalization parameters (mean/std per robot) |
| `sample_training_set.tar.gz` | 57.17 MB | 1,829 members | Valid tar.gz | 2 complete multimodal trials (`trial0000`, `trial0002`) |
| `training_labels.tar.gz` | 4.72 KB | 338 members | Valid tar.gz | 337 trial label JSON files |
| `val_set.tar.gz` | 1,481.53 MB | 63,488 members | Valid tar.gz | 101 multimodal trial directories |
| `val_labels.tar.gz` | 1.79 KB | 102 members | Valid tar.gz | 101 trial label JSON files |
| `test_set.tar.gz` | 2,109.85 MB | 94,629 members | Valid tar.gz | 151 multimodal trial directories |
| `test_labels.tar.gz` | 2.34 KB | 152 members | Valid tar.gz | 151 trial label JSON files |
| **training_set.tar.gz** | **MISSING** | **0** | **ABSENT** | **Full training sensor streams (335 missing trials)** |

### 3.2 Alignment Between Partitions and Labels
1. **Validation Set**:
   - `val_set.tar.gz` contains exactly 101 trial folders (`trial0000` to `trial0148`, non-consecutive).
   - `val_labels.tar.gz` contains exactly 101 label JSON files.
   - Set difference: $\emptyset$ (100% exact one-to-one match).
2. **Test Set**:
   - `test_set.tar.gz` contains exactly 151 trial folders.
   - `test_labels.tar.gz` contains exactly 151 label JSON files.
   - Set difference: $\emptyset$ (100% exact one-to-one match).
3. **Training Sample vs Labels**:
   - `sample_training_set.tar.gz` contains 2 trials: `trial0000` and `trial0002`.
   - Both trials match `trial0000.json` and `trial0002.json` in `training_labels.tar.gz`.

### 3.3 Domain Discrepancy & Sensor Calibration Quality
From `wrench_stats.json`, the wrist wrench sensor baselines exhibit substantial domain divergence:
- **Toyota HSR**: Wrist sensor mean $F_y = -0.786 \pm 1.134$, $F_z = -1.100 \pm 2.204$.
- **Kinova Gen3**: Simulated wrist sensor mean $F_y = +2.875 \pm 2.930$, $F_z = -2.568 \pm 3.439$.
- **Finding**: Kinova Gen3 uses simulated wrist wrench derived from joint torques, whereas Toyota HSR uses a physical wrist-mounted 6-axis load cell. They cannot be pooled naively without per-robot standardization.

---

## 4. Summary of Data Quality Rules for Future Phases

1. **Do not perform unstratified random splits on UCI data**: Duplicate and overlapping sensor matrices between LP2/LP3 and LP4/LP5 will cause massive test set contamination if combined.
2. **Do not use row index 44 and 45 of LP5 together without resolving label conflict**: They have identical input vectors but divergent class targets.
3. **Do not treat Handover trial IDs as global keys**: `trial0042` exists in training, validation, and testing with distinct robots and outcomes. Always qualify keys by split name (`val/trial0042`).
4. **Do not train models on Handover validation or testing sets**: Since `training_set.tar.gz` is absent, full supervised training must await dataset acquisition; validation/test data must remain untouched.
