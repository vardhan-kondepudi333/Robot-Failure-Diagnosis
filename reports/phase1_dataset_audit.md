# PHASE 1 MASTER AUDIT: COMPREHENSIVE DATASET AUDIT, ROBOTICS DATA UNDERSTANDING AND RESEARCH FOUNDATION

**Project Title**: Intelligent Robot Health Monitoring and Failure Prognosis Using Machine Learning  
**Author / Role**: Senior Robotics Engineer, Machine Learning Researcher, Data Scientist, Dataset Analyst & Software Architect  
**Document Status**: Phase 1 Complete — Pending User Review & Approval  
**Timestamp**: November 2026  

---

## EXECUTIVE SUMMARY

This master audit document establishes the scientific, empirical, and architectural foundation for the 12-phase research project on **Intelligent Robot Health Monitoring and Failure Prognosis Using Machine Learning**.

Before initiating machine learning development, a thorough empirical audit was conducted across all files, archives, and metadata present in the project workspace. 

### Key Empirical Findings:
1. **Dataset A (UCI Robot Execution Failures)**:
   - 463 total records across 5 learning problems (LP1: 88, LP2: 47, LP3: 47, LP4: 117, LP5: 164).
   - Exactly 0 missing values; 100% integer format. 15 time steps $\times$ 6 channels = 90 features per record.
   - **Crucial Discovery 1**: `lp2.data` and `lp3.data` contain **100% identical sensor sequences** (max absolute difference = 0.0) across all 47 records, providing dual labels (failure cause vs physical displacement consequence).
   - **Crucial Discovery 2**: All 117 records of `lp4.data` and 46 records of `lp2.data` are **duplicated inside `lp5.data`** with finer-grained label decomposition. Naive pooling would cause catastrophic train-test leakage.
   - **Crucial Discovery 3**: In `lp5.data`, rows 44 and 45 possess identical sensor inputs but conflicting labels (`collision_in_tool` vs `collision_in_part`).

2. **Dataset B (Handover Failure Detection Dataset)**:
   - Evaluates two robotic platforms: Toyota Human Support Robot (HSR) and Kinova Gen3 7-DOF arm across 17 human participants and 22 household objects.
   - 589 total trials planned across the official benchmark:
     - **Training Set**: 337 label JSONs present in `training_labels.tar.gz`. However, the full sensor archive `training_set.tar.gz` is **MISSING** from disk. Only `sample_training_set.tar.gz` (containing 2 full multimodal trials: `trial0000` and `trial0002`) is available.
     - **Validation Set**: 101 trials in `val_set.tar.gz` (1.48 GB) exactly match 101 labels in `val_labels.tar.gz`.
     - **Test Set**: 151 trials in `test_set.tar.gz` (2.11 GB) exactly match 151 labels in `test_labels.tar.gz`.
   - **Crucial Discovery 4**: Trial IDs are **locally scoped** per split: `trial0042` exists in training, validation, and testing with completely different robots and outcomes.

3. **Scientific Feasibility Verdict**:
   - **Failure Detection & Multi-Class Diagnosis**: Fully Supported on UCI and Handover.
   - **Baseline Anomaly Detection**: Fully Supported using nominal/success instances.
   - **Physical Severity Estimation**: Partially Supported via LP3 displacement labels and proposed kinetic shock metrics.
   - **Early Failure Risk Anticipation**: Partially Supported on Handover pre-failure streams; Not Supported on UCI (post-failure only).
   - **Remaining Useful Life (RUL)**: **Not Supported by Current Datasets** (requires run-to-failure continuous degradation logs).

---

## 1. INVENTORY OF AUDITED WORKSPACE FILES

| File Name / Path | Format / Extension | File Size on Disk | Integrity Check | Verified Contents |
|---|---|---|---|---|
| `robot+execution+failures/lp1.data` | ASCII / Text (`.data`) | 27,345 bytes | Valid | 88 records, 15 samples $\times$ 6 channels, 4 classes |
| `robot+execution+failures/lp2.data` | ASCII / Text (`.data`) | 14,606 bytes | Valid | 47 records, 15 samples $\times$ 6 channels, 5 classes |
| `robot+execution+failures/lp3.data` | ASCII / Text (`.data`) | 14,512 bytes | Valid | 47 records, 15 samples $\times$ 6 channels, 4 classes |
| `robot+execution+failures/lp4.data` | ASCII / Text (`.data`) | 33,619 bytes | Valid | 117 records, 15 samples $\times$ 6 channels, 3 classes |
| `robot+execution+failures/lp5.data` | ASCII / Text (`.data`) | 49,158 bytes | Valid | 164 records, 15 samples $\times$ 6 channels, 5 classes |
| `robot+execution+failures/robotfailure.data.html` | HTML Documentation | 6,106 bytes | Valid | Official UCI KDD feature descriptions & citations |
| `robot+execution+failures/format.c` | C Source Code | 540 bytes | Valid | Original donor formatting utility |
| `datasheet.pdf` | Adobe PDF (`.pdf`) | 142,810 bytes | Valid (4 pages) | Comprehensive Gebru et al. datasheet for Handover dataset |
| `class_names.json` | JSON | 580 bytes | Valid | Handover task outcomes & temporal action classes |
| `wrench_stats.json` | JSON | 367 bytes | Valid | Mean and std wrench baselines for Toyota HSR & Kinova Gen3 |
| `sample_training_set.tar.gz` | Gzip Tar Archive | 59,949,643 bytes | Valid (1,829 members) | 2 complete multimodal trials (`trial0000`, `trial0002`) |
| `training_labels.tar.gz` | Gzip Tar Archive | 4,724 bytes | Valid (338 members) | 337 trial outcome label JSON files |
| `val_set.tar.gz` | Gzip Tar Archive | 1,553,494,905 bytes | Valid (63,488 members) | 101 multimodal validation trials |
| `val_labels.tar.gz` | Gzip Tar Archive | 1,791 bytes | Valid (102 members) | 101 trial outcome label JSON files |
| `test_set.tar.gz` | Gzip Tar Archive | 2,212,335,673 bytes | Valid (94,629 members) | 151 multimodal test trials |
| `test_labels.tar.gz` | Gzip Tar Archive | 2,339 bytes | Valid (152 members) | 151 trial outcome label JSON files |
| `training_set.tar.gz` | Gzip Tar Archive | **0 bytes** | **MISSING** | **Full training data archive (335 trials absent)** |

---

## 2. DATASET A: UCI DEEP INSPECTION & SIGNAL ANALYSIS

### 2.1 Empirical Dataset Summary (`reports/uci_dataset_summary.csv`)

| Dataset | Records | Features | Classes | Missing | Internal Duplicates | Force Mean ($\mu$) | Force Std ($\sigma$) | Force RMS | Torque Mean ($\mu$) | Torque Std ($\sigma$) | Torque RMS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **LP1** | 88 | 90 | 4 | 0 | 0 | -40.55 | 213.24 | 217.06 | -14.23 | 105.30 | 106.25 |
| **LP2** | 47 | 90 | 5 | 0 | 1 pair (rows 44, 45) | +26.16 | 43.21 | 50.51 | -8.99 | 40.07 | 41.06 |
| **LP3** | 47 | 90 | 4 | 0 | 1 pair (rows 44, 45) | +26.16 | 43.21 | 50.51 | -8.99 | 40.07 | 41.06 |
| **LP4** | 117 | 90 | 3 | 0 | 1 pair (rows 24, 44) | -56.63 | 351.64 | 356.17 | +0.25 | 62.93 | 62.93 |
| **LP5** | 164 | 90 | 5 | 0 | 1 pair + 1 conflicting | -32.90 | 300.25 | 302.05 | -2.41 | 57.48 | 57.53 |

### 2.2 Class Breakdown and Imbalance Ratios (`reports/class_distribution.csv`)

- **LP1 (Approach to Grasp)**:
  - `obstruction`: 34 (38.64%) [Majority]
  - `normal`: 21 (23.86%)
  - `collision`: 17 (19.32%)
  - `fr_collision`: 16 (18.18%) [Minority, Imbalance Ratio = 2.12]
- **LP2 (Transfer of Part)**:
  - `normal`: 20 (42.55%) [Majority]
  - `left_col`: 9 (19.15%)
  - `back_col`: 7 (14.89%)
  - `front_col`: 6 (12.77%)
  - `right_col`: 5 (10.64%) [Minority, Imbalance Ratio = 4.00]
- **LP3 (Position of Part Post-Failure)**:
  - `ok`: 20 (42.55%) [Majority]
  - `moved`: 15 (31.91%)
  - `slightly_moved`: 9 (19.15%)
  - `lost`: 3 (6.38%) [Minority, Imbalance Ratio = 6.67]
- **LP4 (Approach to Ungrasp)**:
  - `collision`: 72 (61.54%) [Majority]
  - `normal`: 24 (20.51%)
  - `obstruction`: 21 (17.95%) [Minority, Imbalance Ratio = 3.43]
- **LP5 (Motion with Part)**:
  - `collision_in_part`: 47 (28.66%) [Majority]
  - `normal`: 44 (26.83%)
  - `bottom_collision`: 26 (15.85%)
  - `collision_in_tool`: 26 (15.85%)
  - `bottom_obstruction`: 21 (12.80%) [Minority, Imbalance Ratio = 2.24]

---

## 3. DATASET B: HANDOVER DATASET DEEP INSPECTION

### 3.1 Datasheet & Architectural Summary
- **Citation**: Thoduka, Hochgeschwender, Gall, & Plöger, *"A Multimodal Handover Failure Detection Dataset and Baselines"*, IEEE ICRA 2024.
- **Platforms**:
  1. *Toyota Human Support Robot (HSR)*: Mobile base, omnidirectional drive, 4-DOF arm + wrist pitch/yaw/roll, 6-axis wrist force-torque sensor.
  2. *Kinova Gen3*: 7-DOF articulated manipulator, simulated wrist wrench computed via joint torque inverse dynamics.
- **Participants**: 17 distinct human subjects; 22 diverse household objects.
- **Tasks**:
  - *Robot-to-Human Handover (R2H)*: Robot approaches holding an object; human grasps or fails to grasp.
  - *Human-to-Robot Handover (H2R)*: Human approaches offering an object; robot grasps or fails.

### 3.2 Label Breakdown Across Partitions (`reports/handover_dataset_summary.csv`)

| Partition | Total Trials | Toyota HSR | Kinova Gen3 | R2H Task | H2R Task | Success | No Approach | No Grasp | No Release | Drop | Archive Status on Disk |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Training** | 337 | 276 | 61 | 168 | 169 | 90 | 69 | 34 | 45 | 99 | **2 samples in `sample_training_set.tar.gz` (335 missing)** |
| **Validation** | 101 | 72 | 29 | 51 | 50 | 25 | 26 | 13 | 12 | 25 | **Complete (1.48 GB, 101 trials)** |
| **Testing** | 151 | 97 | 54 | 78 | 73 | 41 | 36 | 19 | 17 | 38 | **Complete (2.11 GB, 151 trials)** |
| **Total** | **589** | **445** | **144** | **297** | **292** | **156** | **131** | **66** | **74** | **162** | **100% verified against datasheet Table 1** |

---

## 4. CROSS-DATASET COMPARISON MATRIX

| Dimension | Dataset A: UCI Execution Failures | Dataset B: Handover Failure Detection | Compatibility Assessment |
|---|---|---|---|
| **Primary Kinematics** | Fixed industrial arm (PUMA) | Mobile HSR (4-DOF) & Kinova Gen3 (7-DOF) | Incompatible kinematic base frames |
| **Sensor Modalities** | 6-axis Wrist Force/Torque | RGB, Optical Flow, Joint States, Wrench | Wrench is the only shared modality |
| **Sensor Units** | Raw ADC integer counts ($[-3617, 1016]$) | Calibrated SI units (N and Nm, $[-50, 50]$) | Requires independent Z-score standardization |
| **Sampling Rate** | $\approx 47.6$ Hz (15 pts / 315 ms) | $\approx 100$ Hz raw, 30 Hz resampled | Resampling or invariant feature pooling required |
| **Temporal Span** | 0.315 seconds (Post-failure only) | 10–15 seconds (Full execution lifecycle) | Dataset B supports prognosis; Dataset A does not |
| **Failure Labels** | Physical jamming, collisions, obstructions | Behavioral & interaction failures (drop, no grasp) | Incompatible semantics; must not be merged |
| **Feasible Machine Learning Role** | **Primary Benchmark** (Phases 2–6) | **Secondary Validation & Transfer** (Phases 7–10) | Hierarchical multi-dataset evaluation |

---

## 5. GENERATED VISUALIZATION ARTIFACTS

All 7 publication-grade figures have been generated and saved to `reports/figures/`:

1. `reports/figures/uci_class_distribution.png`: 5-panel distribution with class sample counts, percentages, and imbalance indicators.
2. `reports/figures/uci_sensor_signals.png`: Multi-channel time-series trajectories over 15 sample steps contrasting normal vs collision vs obstruction.
3. `reports/figures/uci_force_analysis.png`: Boxplot distributions of $F_x, F_y, F_z$ highlighting extreme impact excursions ($-3617$).
4. `reports/figures/uci_torque_analysis.png`: Boxplot distributions of $T_x, T_y, T_z$ showing torsional moments upon off-axis binding.
5. `reports/figures/uci_correlation_heatmap.png`: Inter-channel cross-talk matrix ($F_x \leftrightarrow T_y$) and temporal autocorrelation matrix ($r > 0.94$).
6. `reports/figures/handover_sample_visualization.png`: 4-tier synchronized multimodal stream from `trial0000` (wrench forces, torques, joint efforts, and action states).
7. `reports/figures/dataset_comparison.png`: Quantitative log-scale dimensional comparison and qualitative architectural matrix.

---

## 6. SCIENTIFIC FEASIBILITY VERDICT ACROSS PROJECT MODULES

| Module | Data Required | Current Status | Scientific Verdict |
|---|---|---|---|
| **1. Failure Detection** | Normal & Failure labels | **Fully Supported** | UCI (109 normal / 354 failure); Handover (156 success / 433 failure). |
| **2. Failure Classification** | Granular failure types | **Fully Supported** | UCI (14 sub-classes); Handover (4 outcome classes). |
| **3. Anomaly Detection** | Baseline nominal data | **Fully Supported** | Unsupervised one-class models can train solely on normal runs. |
| **4. Severity Estimation** | Physical severity index | **Partially Supported** | Discrete displacement supported via LP3; continuous mechanical severity requires proposed Physical Severity Index (PSI). |
| **5. Failure Risk Estimation** | Pre-failure time series | **Partially Supported** | Feasible on Handover pre-failure streams; Impossible on UCI (post-failure only). |
| **6. Remaining Useful Life** | Run-to-failure wear data | **Not Supported** | Neither dataset contains wear degradation. RUL cannot be claimed without external wear data. |
| **7. Cross-Robot Adaptation** | Multi-robot sensor data | **Partially Supported** | Handover's Toyota HSR vs Kinova Gen3 supports cross-platform domain adaptation. |

---

## 7. STRICT SCIENTIFIC DIRECTIVES & NEXT STEPS

1. **No ML model training occurred in Phase 1**: All requirements were satisfied through rigorous empirical data auditing.
2. **Phase 2 Boundary**: Phase 2 must only proceed after the user reviews and formally approves this complete Phase 1 report.
3. **Phase 2 Scope**: Phase 2 will engineer domain-invariant, physics-informed features (spatial norms, kinetic energy envelopes, FFT spectral coefficients, and wavelets) across Dataset A.
