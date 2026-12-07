# Dataset Compatibility & Cross-Dataset Harmonization Report

**Project**: Intelligent Robot Health Monitoring and Failure Prognosis Using Machine Learning  
**Phase**: Phase 1 — Comprehensive Dataset Audit and Research Foundation  
**Auditor**: Senior Robotics Engineer, Data Scientist & ML Researcher  

---

## 1. Multi-Criteria Dataset Comparison

The following 15-point criteria matrix scientifically contrasts Dataset A (UCI Robot Execution Failures) and Dataset B (Handover Failure Detection Dataset):

| # | Comparison Criterion | Dataset A: UCI Robot Execution Failures | Dataset B: Handover Failure Detection Dataset |
|---|---|---|---|
| **1** | **Robot Type** | Unimation PUMA / industrial assembly robot | Toyota Human Support Robot (HSR) & Kinova Gen3 7-DOF arm |
| **2** | **Robot Task** | Precise industrial peg-in-hole assembly & part insertion | Dynamic human-to-robot (H2R) & robot-to-human (R2H) handover |
| **3** | **Data Collection Method** | Automated execution with programmed physical obstacles & misalignments | Interactive trials with 17 human subjects and 22 household objects |
| **4** | **Sensor Types** | Wrist-mounted 6-axis Force/Torque sensor | 6-axis wrist load cell (HSR) / joint torque estimator (Kinova), joint encoders, head RGB camera |
| **5** | **Force Measurements** | $F_x, F_y, F_z$ in uncalibrated ADC integer units ($[-3617, 462]$) | $F_x, F_y, F_z$ in physical Newtons (N) ($[-50, 50]$ N nominal) |
| **6** | **Torque Measurements** | $T_x, T_y, T_z$ in uncalibrated ADC integer units ($[-824, 1016]$) | $T_x, T_y, T_z$ in physical Newton-meters (Nm) ($[-10, 10]$ Nm nominal) |
| **7** | **Available Modalities** | Uni-modal: Force/Torque signals only | Multi-modal: Wrench, Joint angles/velocities/efforts, Optical flow, RGB video |
| **8** | **Sampling Frequency** | $\approx 47.6$ Hz ($15$ points in $315$ ms window, $\Delta t = 21$ ms) | $\approx 100$ Hz raw wrench; resampled to $30$ Hz frame-synchronized stream |
| **9** | **Time-Series Structure** | Fixed uniform window: $T=15$ steps post-failure detection | Variable length: $T \approx 200 - 600$ frames ($6 - 20$ s) covering full execution |
| **10** | **Total Records / Trials** | 463 physical records across 5 learning tasks (LP1: 88, LP2: 47, LP3: 47, LP4: 117, LP5: 164) | 589 total recorded trials (Training: 337 labels, Validation: 101 trials, Testing: 151 trials) |
| **11** | **Failure Categories** | Task-specific: Collision, Front/Back/Left/Right Col, Obstruction, Bottom Col/Obs, Lost, Moved | Interaction-specific: `no approach`, `no grasp` (R2H), `no release` (H2R), `drop` |
| **12** | **Success / Failure Labels** | Binary & multi-class: `normal` vs failure types (LP3: `ok` vs displacement) | Binary & multi-class: `success` vs failure outcomes + per-frame action states |
| **13** | **Data Dimensions** | Flat $(463, 90)$ or 3D tensor $(463, 15, 6)$ | High-dimensional multimodal tensors: Wrench $(N, 6)$, Joints $(N, 13)$, Video $(M, 3, H, W)$ |
| **14** | **Data Quality** | 0 missing values; contains duplicate and overlapping trials across LP subsets | 0 missing values in provided archives; 100% label-data parity in val/test |
| **15** | **Dataset Limitations** | Post-failure only; no pre-failure horizon; no physical engineering units; small sample size | Full training archive (`training_set.tar.gz`) missing from disk; only 2 training samples |

---

## 2. Sensor Channel Compatibility & Mapping

Both datasets share the fundamental 6-axis spatial wrench vector:

$$\mathbf{w}(t) = \begin{bmatrix} F_x(t) & F_y(t) & F_z(t) & T_x(t) & T_y(t) & T_z(t) \end{bmatrix}^T \in \mathbb{R}^6$$

However, direct numerical alignment is **strictly prohibited** due to the following domain discrepancies:

1. **Unit and Scale Disparity**:
   - Dataset A signals are unscaled integer sensor counts directly from the ADC buffer.
   - Dataset B signals are calibrated SI units (Newtons and Newton-meters).
   - *Resolution*: Z-score normalization or standard statistical moment scaling (zero-mean, unit-variance) is mathematically mandatory before any cross-dataset feature evaluation.

2. **Coordinate Frame Disparity**:
   - The tool-center point (TCP) frame orientation differs between an industrial PUMA assembly arm, a mobile Toyota HSR, and an articulated Kinova Gen3 arm.
   - Directional forces (e.g., $F_x$) cannot be assumed to point along the same Cartesian task axis.
   - *Resolution*: Coordinate-invariant feature representations must be used, such as composite force magnitude $\|\mathbf{F}(t)\|_2$, torque magnitude $\|\mathbf{T}(t)\|_2$, power consumption $P(t) = \boldsymbol{\tau} \cdot \dot{\mathbf{q}}$, and spectral energy envelopes.

---

## 3. Feasibility of Cross-Dataset Machine Learning Tasks

### 3.1 Independent Model Training
- **Dataset A (UCI)**: **Fully Supported**. All 5 LP files are completely available locally. Supervised classification and unsupervised anomaly detection models can be developed and validated immediately using cross-validation.
- **Dataset B (Handover)**: **Temporarily Blocked for Training**. Because `training_set.tar.gz` is missing from the environment, full training is blocked. Validation and test sets cannot be used for training without violating fundamental machine learning methodology.

### 3.2 External Validation
- Direct zero-shot transfer (testing a classifier trained on UCI directly on Handover) will fail if raw values or task-specific class heads are used.
- However, **Binary Anomaly Detection** transfer is feasible: an anomaly detector trained on UCI "normal" assembly runs can evaluate Handover "success" runs after feature normalization and invariant feature mapping.

### 3.3 Transfer Learning & Domain Adaptation
- Pretraining feature extractors (e.g., a 1D Temporal Convolutional Network or Autoencoder) on wrench profiles from one platform to learn generalized contact dynamics, followed by domain adaptation (e.g., Maximum Mean Discrepancy or Correlation Alignment) onto another robot platform, represents a sound scientific objective.

---

## 4. Strict Scientific Directives

> [!WARNING]
> **DO NOT DIRECTLY CONCATENATE DATASET A AND DATASET B**:
> Concatenating raw UCI records with Handover records into a single training dataframe is scientifically invalid and will produce degenerate models due to severe unit, temporal, and semantic mismatch.

> [!WARNING]
> **DO NOT COMBINE DIVERGENT TARGET LABELS ARBITRARILY**:
> UCI "obstruction" is a rigid physical constraint during industrial mating; Handover "no approach" is a human behavioral failure. They must not be forced into a single monolithic target column without explicit, justified multi-task formulation.
