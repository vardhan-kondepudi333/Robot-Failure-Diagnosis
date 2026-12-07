# Phase 9 Methodology

This chapter describes the methods implemented in Phases 1-8B as they exist in the code and reports. Figure numbers refer to `reports/figures/phase9/`.

## 1. Problem formulation

Each dataset-task is treated as a separate supervised or semi-supervised learning problem on **recorded** executions.

- **Classification:** given an observation $\mathbf{x}$ (a sensor window, recording or row), predict a failure category $y \in \mathcal{C}_d$, where the label set $\mathcal{C}_d$ belongs to dataset $d$ and differs across datasets.
- **Anomaly detection:** learn a score $s(\mathbf{x})$ from normal observations only, and flag $\mathbf{x}$ as abnormal when $s(\mathbf{x}) > \tau$, with $\tau$ fixed on normal validation data.
- **Not formulated:** forecasting a failure before it happens, or remaining useful life. The labels describe the outcome of a completed execution or a concurrent state.

## 2. Dataset selection

Phase 1 audited UCI and Handover. Phase 8A screened 14 further candidates by robot type, sensor availability, labels, licence, size and access, and integrated 5 (`phase8a_dataset_research.md`). Candidates rejected or listed as manual download only are not used.

## 3. Dataset characteristics

| Dataset | Platform | Signals | Unit of observation | Usable observations | Labels |
|---|---|---|---|---|---|
| UCI Robot Execution Failures [L1] | not named | wrist Fx, Fy, Fz, Tx, Ty, Tz, uncalibrated counts | 15x6 post-failure window | 461 (5 tasks) | LP1-LP5 failure / position classes |
| Handover Failure Detection [L3] | Toyota HSR, Kinova Gen3 | six-channel wrench (units undocumented) | completed handover trial | 575 | success, no approach, no grasp (R2H) or no release (H2R), drop |
| UR3 CobotOps [L8] | Universal Robots UR3 | joint current and speed, tool current (~1 Hz) | row with 10-row rolling window | 7355 | grip lost; protective stop (concurrent flags) |
| voraus-AD [L4] | Yu-Cobot 6-axis | 130 controller signals (100 Hz file) | pick-and-place sample | 2122 | normal + 12 anomaly types |
| KUKA LWR4+ [L7] | KUKA LWR4+ | 7 external joint torques, 1 kHz, Nm | 1.024 s window | 28641 | free motion, intentional contact, accidental collision |
| AURSAD [L5] | UR3e + OnRobot screwdriver | 21 signals: currents, TCP force/torque, joint velocity, tool acceleration (100 Hz) | screwdriving recording | 1500 after deduplication | normal, damaged screw, extra component, missing screw |
| ME-AD [L9] | Mitsubishi RV-7FM-D1-S15 | joint torque, velocity, acceleration (~281 Hz) | operation cycle | 120 per official task | healthy (first 70 cycles) / faulty (last 50) |

## 4. Data preprocessing

Every dataset has its own module (Figure 2, Figure 5):

- **UCI:** parse the five LP files; build overlap groups that link records sharing a hash, the same rows reordered, at least 3 identical rows, or a time-shifted run of at least 3 rows; quarantine LP5_044 and LP5_045 (identical sensors, conflicting labels).
- **Handover:** stream sensor arrays from the tar archives without extraction; exclude recordings whose six channels are all constant (a rule fixed before training that does not look at labels; 14 excluded); resample to 100 Hz.
- **UR3 CobotOps:** drop 54 rows with missing values (no imputation); exclude temperatures, time and cycle number as inputs.
- **voraus-AD:** compute per-sample statistics of 130 signals; exclude time, action and program-state columns.
- **KUKA:** hash every window (0 duplicates); keep file order.
- **AURSAD:** keep the tightening phase; hash each recording; remove 120 recordings from 60 conflicting duplicate pairs and 422 redundant copies (2042 → 1500); exclude screwdriver output registers, commanded values, temperatures and recording length.
- **ME-AD:** read CSV files directly from the archive; trim edges; remove samples around acceleration read errors; correct motor direction; exclude undocumented columns 25-36.

## 5. Feature engineering

**UCI** (Figure 6): four representations. `raw_90` holds the 90 values. `statistical_90` holds 15 statistics per channel (mean, std, var, min, max, median, range, RMS, peak-to-peak, skew, kurtosis, sum of squares, first-difference mean and std, max absolute value). `physics_13` holds resultant force and torque statistics and bounded fractions. `combined_122` holds statistical, physics and 19 temporal features. A formula audit recomputed all 122 features independently. It corrected zero-crossing counting, replaced unbounded ratios with fractions in [0, 1], and renamed features that implied calibrated physics (for example `F_kinetic_energy` became `F_resultant_sum_squares`).

The resultant force at time step $t$ is

$$|F|(t) = \sqrt{F_x(t)^2 + F_y(t)^2 + F_z(t)^2}, \qquad |T|(t) = \sqrt{T_x(t)^2 + T_y(t)^2 + T_z(t)^2}.$$

**Handover:** per-channel and magnitude statistics plus early/middle/late window means and standard deviations, giving 138 features. The 8 `integrated_square` features grow with recording length and were excluded before testing, leaving 130.

**Phase 8A:** UR3 uses current values plus 10-row rolling mean and standard deviation (no future rows), giving 39 features. voraus-AD uses mean, std, min, max and RMS of 130 signals (650). KUKA uses 8 position-invariant statistics for each of 7 joints (56). AURSAD uses 5 statistics of 21 signals (105). ME-AD uses 8 statistics for each of 6 joints (48).

## 6. Leakage prevention

| Mechanism | Where |
|---|---|
| Overlap-aware groups (not just exact hashes) | UCI |
| Nested cross-validation (selection inside the outer training fold) [L25, L26] | UCI |
| Official partitions; test features extracted only after the model was frozen | Handover |
| Chronological whole-cycle blocks | UR3 |
| Whole recording settings held out per class | voraus-AD diagnosis |
| File-order blocks of 50 windows | KUKA |
| Deduplication before splitting; chronological 10-recording blocks | AURSAD |
| README cycle ranges; unlabelled cycles never scored | ME-AD |
| Imputer and scaler fitted on training rows only (verified for 6 of 6 Phase 8A pipelines) | all |
| Target-derived and time-dependent columns excluded | UR3, voraus-AD, AURSAD, ME-AD |
| Test data never used for selection; 16 of 16 Phase 8A scores reproduced from saved models | all |

## 7. Model selection

- **UCI (Phase 5):** inner 3-fold selection over algorithm families and representations, ranked by macro F1 then balanced accuracy; outer 5 folds repeated 5 times. Final models were refit on all records; nested macro F1 is the quoted estimate.
- **Handover (Phase 7):** 34 configurations ranked by validation macro F1, then balanced accuracy, then grid order.
- **Phase 8A:** 6 families (Logistic Regression, RBF SVM, Random Forest, Extra Trees, Histogram Gradient Boosting, KNN), each inside a median-imputer and standard-scaler pipeline with class weighting where available. Selection by validation macro F1; one test evaluation.

## 8. Hyperparameter tuning

Phase 8A grids are small and fixed: Logistic Regression C ∈ {0.1, 1, 10}; SVM C ∈ {1, 10}; Random Forest and Extra Trees `min_samples_leaf` ∈ {1, 5} with 300 trees; Histogram Gradient Boosting learning rate ∈ {0.05, 0.1} with max depth 4 and 200 iterations; KNN k ∈ {5, 15}. Kernel and neighbour models train on a stratified subsample of at most 5000 rows. The Handover selected model is Histogram Gradient Boosting (learning rate 0.03, max depth 3, per-robot scaling). UCI hyperparameters are in `final_model_selection.md`.

## 9. Anomaly detection

Detectors are fitted on **normal training observations only** after median imputation and standardisation. Three detectors are compared: Isolation Forest [L17] (300 trees), One-Class SVM [L18] (RBF, ν = 0.05) and a Mahalanobis distance with Ledoit-Wolf shrinkage. Isolation Forest was fixed in advance as the saved detector. The anomaly score is $s(\mathbf{x}) = -\,\text{score\_samples}(\mathbf{x})$. The threshold is

$$\tau = Q_{0.95}\big(\{s(\mathbf{x}) : \mathbf{x} \in \text{normal validation}\}\big),$$

and $\mathbf{x}$ is abnormal when $s(\mathbf{x}) > \tau$. For UCI the threshold is the 95th percentile of out-of-fold normal training scores. ME-AD adds per-joint detectors and a healthy-drift control.

## 10. Severity assessment (UCI only, experimental)

$$\text{ASI} = 0.4\,\frac{\max_t |F|(t)}{60} + 0.3\,\frac{\sum_t |F|(t)^2}{50000} + 0.3\,\frac{\max_t |T|(t)}{15}$$

The value is dimensionless and computed from uncalibrated counts. It is reported with its percentile among the task's normal training records and a category relative to them (within the normal range at or below the 95th percentile; upper tail at or below the maximum; above all normal records). Ordinal validity was tested on LP3 position classes with Spearman, Kendall and Jonckheere-Terpstra tests, Holm-adjusted pairwise tests with Cliff's delta, and a sensitivity analysis over 2000 random constant settings.

## 11. Explainability

- **Grouped permutation importance:** all features of one signal are permuted together, and the drop in macro F1 is averaged over repeats. It uses UCI held-out outer folds, Handover validation trials, and Phase 8A validation rows; never test data.
- **Impurity importance and TreeSHAP [L22]:** computed for tree models only and reported descriptively. They are not applied to Gradient Boosting in Phase 5.
- **Local occlusion:** for one prediction, replace one feature (UCI) or one signal group (Phase 7-8A) with its training median and record the change in predicted-class probability or anomaly score.
- **Per-class F1 drop and class-mean comparisons.**

## 12. Cross-robot evaluation

On Handover, separate source models were trained and selected on one robot's training and validation trials and tested on the other robot's test trials. Two variants were run: no adaptation (source statistics) and target-normalised (scaling with statistics from the target robot's unlabelled training trials). The comparison is the difference from a model trained on the target robot, with a bootstrap CI.

## 13. Cross-dataset evaluation

A compatibility review found no shared failure category or shared robot, so failure transfer was **not run**. Feasible analyses were run on normal data only: per-channel Wasserstein distance between UR3 and UR3e joint currents, and domain separability with a classifier and 5-fold ROC-AUC. Within-dataset shift tests (voraus-AD settings, ME-AD operations) complement these.

## 14. Dashboard integration

`MultiDatasetPredictionInterface` routes each request to the one registered pipeline. Every model file is checked against its SHA-256 before loading, inputs are validated (identifier, platform, dimensions, feature order, missing values) and no fallback model is used. The Streamlit dashboard (Figure 13) presents predictions, explanations and the saved results. It demonstrates on training and validation records only.

## 15. Experimental metrics

For class $c$ with precision $P_c = \frac{TP_c}{TP_c + FP_c}$ and recall $R_c = \frac{TP_c}{TP_c + FN_c}$:

$$F1_c = \frac{2P_cR_c}{P_c + R_c}, \qquad \text{Macro F1} = \frac{1}{|\mathcal{C}|}\sum_c F1_c, \qquad \text{Balanced accuracy} = \frac{1}{|\mathcal{C}|}\sum_c R_c.$$

Weighted F1 weights $F1_c$ by class support. ROC-AUC is one-vs-rest macro for multi-class tasks. For detectors: $\text{FPR} = \frac{FP}{FP + TN}$, $\text{FNR} = \frac{FN}{FN + TP}$, plus ROC-AUC and PR-AUC. Confidence intervals are 95% percentile bootstrap intervals that resample **whole groups** (500 repeats in Phase 8A), so correlated rows stay together. Macro F1 is the primary metric because several tasks are imbalanced (UR3 accuracy 0.968 hides grip-loss macro F1 0.597).
