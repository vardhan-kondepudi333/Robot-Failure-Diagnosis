# Comparative Machine Learning-Based Robot Failure Diagnosis Across Heterogeneous Robotic Datasets

### B.Tech Project Report: Intelligent Robot Health Monitoring Using Machine Learning

*Final reviewed copy (Phase 10, 2026-11-22). The Phase 9 original is preserved unchanged as `reports/phase9_final_project_report.md`; the changes are listed in the Phase 10 review log at the end. No technical result was changed.*

*Original project title: "Intelligent Robot Health Monitoring and Failure Prognosis Using Machine Learning." The data support diagnosis and detection of recorded failures but not prognosis, so the report uses the title above (see Chapter 3).*

---

## Abstract

This project evaluates standard machine-learning methods for diagnosing and detecting failures in recorded robot executions across seven public datasets: UCI Robot Execution Failures, Handover Failure Detection, UR3 CobotOps, voraus-AD, KUKA LWR4+ joint-torque collisions, AURSAD and ME-AD. Together they cover seven named robot platforms and one unnamed platform. Each dataset has its own preprocessing, features and validation design, chosen to prevent data leakage. Seventeen task models (11 classifiers, 6 anomaly detectors, plus 4 UCI detectors stored inside the UCI bundles) are frozen, checksum-verified and served through a unified, dataset-specific prediction interface and a 12-page Streamlit dashboard. Macro F1 ranges from 0.300 (voraus-AD, unseen recording settings) to 0.989 (KUKA contact classification). The Handover held-out test gives macro F1 0.487 and accuracy 0.500 on 148 trials. Holding out recording settings lowers voraus-AD diagnosis from 0.975 to 0.300. Cross-robot transfer lowers Handover macro F1 by 0.147-0.399. Anomaly detectors are strong on UCI (ROC-AUC 0.984-1.000) and fail on unseen ME-AD operations (0.067-0.612). The main finding is that evaluation design changes conclusions more than algorithm choice. The system diagnoses recorded executions; it does not predict future failures.

## List of figures

| Figure | File | Title |
|---|---|---|
| 1 | `figures/phase9/fig01_overall_architecture.png` | Overall project architecture |
| 2 | `figures/phase9/fig02_dataset_integration.png` | Dataset integration architecture |
| 3 | `figures/phase9/fig03_datasets_platforms.png` | Datasets, robot platforms and sensor modalities |
| 4 | `figures/phase9/fig04_ml_workflow.png` | ML workflow |
| 5 | `figures/phase9/fig05_preprocessing_pipeline.png` | Dataset-specific preprocessing decisions |
| 6 | `figures/phase9/fig06_feature_engineering.png` | Feature engineering workflow |
| 7 | `figures/phase9/fig07_evaluation_methodology.png` | Evaluation methodology |
| 8 | `figures/phase9/fig08_classification_comparison.png` | Failure classification results per dataset |
| 9 | `figures/phase9/fig09_anomaly_comparison.png` | Anomaly detection results |
| 10 | `figures/phase9/fig10_cross_robot.png` | Cross-robot evaluation (Handover) |
| 11 | `figures/phase9/fig11_cross_dataset.png` | Generalisation across settings, operations and datasets |
| 12 | `figures/phase9/fig12_xai_importance.png` | Top-5 permutation importance |
| 13 | `figures/phase9/fig13_dashboard_architecture.png` | Dashboard architecture |
| 14 | `figures/phase10_final_system_architecture.png` | Final system architecture (Phase 10) |

## List of tables

Table 3.1 Objectives · Table 4.1 Integrated datasets · Table 6.1 Implementation layers · Table 7.1 Classification · Table 7.2 Anomaly detection · Table 7.3 Generalisation · Table 7.4 Top signals · Table 9.1 Research questions

---

## Abbreviations

| Term | Meaning |
|---|---|
| AD | Anomaly detection |
| ASI | (Experimental) Abnormality Severity Index |
| AUC / ROC-AUC | Area under the receiver operating characteristic curve |
| CBM | Condition-based maintenance |
| CI | Confidence interval (95%, group bootstrap) |
| CV | Cross-validation |
| F/T | Force/torque |
| FPR / FNR | False-positive rate / false-negative rate |
| H2R / R2H | Human-to-robot / robot-to-human handover |
| HGB | Histogram Gradient Boosting |
| HSR | Toyota Human Support Robot |
| IF | Isolation Forest |
| LP1-LP5 | UCI learning problems 1-5 |
| OCSVM | One-Class Support Vector Machine |
| OOF | Out-of-fold |
| PHM | Prognostics and health management |
| RF / ET | Random Forest / Extra Trees |
| RUL | Remaining useful life |
| SHAP | SHapley Additive exPlanations |
| TCP | Tool centre point |

---

## Chapter 1: Introduction

### 1.1 Background

Robots operating in factories and alongside people can fail through collisions, obstructions, dropped parts, failed handovers, screwdriving faults and gradual actuator wear. Condition monitoring and fault diagnosis aim to recognise such events from sensor data [15, 16]. Diagnosis identifies a fault that has occurred; prognosis predicts future failure or remaining useful life [15].

### 1.2 Motivation

Public robot failure datasets now exist for several platforms [1, 3-9], but each uses different sensors, labels and protocols. Studies across science show that data leakage and selection bias can inflate reported performance [24-27]. A B.Tech project can contribute by evaluating these datasets carefully and honestly rather than by proposing a new algorithm.

### 1.3 Scope

Offline diagnosis and anomaly detection on recorded data from seven datasets; leakage-aware evaluation; generalisation tests; explanations; an experimental UCI abnormality index; a prediction interface and dashboard. Not in scope: new algorithms, live robots, forecasting, RUL.

### 1.4 Report organisation

Chapter 2 reviews literature; 3 states the problem and objectives; 4 describes datasets; 5 the methodology; 6 the architecture; 7 the experimental results; 8 the dashboard; 9 the discussion; 10 the conclusion and future scope.

---

## Chapter 2: Literature Survey

The full review with 29 verified references is `phase9_literature_review.md`, with a 15-field comparison table in `phase9_literature_comparison.csv`. Summary:

| Theme | Key works | Relevance |
|---|---|---|
| Robot failure diagnosis | Seabra Lopes & Camarinha-Matos [1, 2]; Lei et al. [16]; Jardine et al. [15] | Origin of UCI; diagnosis vs prognosis |
| Manipulation failures | Thoduka et al. [3]; FINO-Net [10] | Handover dataset; multimodal deep detection |
| Collision detection | Haddadin et al. [12]; Zhang et al. [7] | KUKA dataset; 99.6% reported by its authors |
| Industrial condition monitoring | Qiao & Weiss [14]; AURSAD [5, 6]; UR3 CobotOps [8] | PHM needs reference data and validation |
| Robot anomaly detection | voraus-AD [4]; LSTM-VAE [11]; ME-AD [9]; Grambow et al. [13]; IF [17]; OCSVM [18]; survey [19] | Detector methods; limited cross-task generality |
| Evaluation validity | Kaufman et al. [24]; Varma & Simon [25]; Cawley & Talbot [26]; Kapoor & Narayanan [27] | Leakage and selection bias |
| Classifiers | Random Forests [20]; Extra Trees [21] | Selected models |
| Explainability | SHAP [22]; explainable robots review [23] | Attribution is not causation |
| Domain shift and temporal models | Wilson & Cook [28]; Ismail Fawaz et al. [29] | Future work |

**Gap (see `phase9_research_gap.md`):** among the reviewed sources, these robot datasets are evaluated individually, and leakage-aware partitions, fixed-threshold detector operating points and explicit shift tests are not reported together.

---

## Chapter 3: Problem Statement and Objectives

### 3.1 Problem statement

> How can recorded robot sensor data from heterogeneous public datasets be used to diagnose execution failures and detect anomalous executions with standard machine-learning methods, under evaluation designs that prevent data leakage, and how well do the resulting models hold up when recording conditions, operations or robot platforms change?

### 3.2 Why "prognosis" is not claimed

UCI windows are recorded after a failure is detected. Handover, voraus-AD, KUKA and AURSAD contain completed episodes. UR3 labels are concurrent flags. ME-AD has degradation but no RUL ground truth. None of these supports predicting failures in advance.

### 3.3 Objectives and status

**Table 3.1: Objectives and their status.**

| # | Objective | Status |
|---|---|---|
| O1 | ML-based failure diagnosis of recorded executions | Achieved |
| O2 | Integrate heterogeneous datasets | Achieved (separate pipelines) |
| O3 | Compare classification algorithms | Partially achieved |
| O4 | Unsupervised anomaly detection | Partially achieved |
| O5 | Experimental abnormality assessment | Experimental |
| O6 | Explainable diagnosis | Achieved (descriptive) |
| O7 | Generalisation across conditions and robots | Evaluated; generalisation not demonstrated |
| O8 | Unified multi-dataset prediction architecture | Achieved |
| O9 | Interactive dashboard | Achieved |

### 3.4 Research questions

RQ1 classification effectiveness; RQ2 variation across datasets; RQ3 effect of recording-condition leakage; RQ4 cross-robot generalisation; RQ5 anomaly detection without labels; RQ6 influential sensor features; RQ7 common dataset-specific architecture. Hypotheses and outcomes are in `phase9_research_questions.md` and summarised in Chapter 9.

---

## Chapter 4: Dataset Description

**Table 4.1: Integrated datasets (Figure 3).**

| Dataset | Platform | Sensors | Unit | Usable | Classes / labels | Licence |
|---|---|---|---|---|---|---|
| UCI Robot Execution Failures [1] | not named | wrist F/T, 15 steps x 6 channels, uncalibrated counts | window | 461 | LP1: normal, collision, front collision, obstruction; LP2: normal, front/back/left/right collision; LP3: ok, slightly moved, moved, lost; LP4: normal, collision, obstruction; LP5: normal, bottom collision, bottom obstruction, collision in part, collision in tool | UCI |
| Handover [3] | Toyota HSR, Kinova Gen3 | 6-channel wrench (units undocumented) | trial | 575 | success, no approach, no grasp / no release, drop | CC BY 4.0 |
| UR3 CobotOps [8] | UR3 | joint currents, speeds, tool current (~1 Hz) | row | 7355 | grip lost; protective stop | CC BY 4.0 |
| voraus-AD [4] | Yu-Cobot | 130 controller signals (100 Hz) | sample | 2122 | normal + 12 anomaly types | CC BY-NC-SA 4.0 |
| KUKA LWR4+ [7] | KUKA LWR4+ | 7 joint torques, 1 kHz, Nm | 1.024 s window | 28641 | free motion, intentional contact, accidental collision | CC BY 4.0 |
| AURSAD [5] | UR3e + OnRobot screwdriver | currents, TCP F/T, joint velocity, tool accel. (100 Hz) | recording | 1500 | normal, damaged screw, extra component, missing screw | CC BY 4.0 |
| ME-AD [9] | Mitsubishi RV-7FM-D1-S15 | joint torque, velocity, acceleration (~281 Hz) | cycle | 120 per task | healthy / faulty (joint 3 lubricant loss) | CC BY-SA 4.0 (Zenodo) |

**Data-quality findings.**
- UCI: LP2 and LP3 share sensor data in the same order; every LP4 sequence appears in LP5; two LP5 records conflict.
- AURSAD: 964 recordings in exact duplicate pairs, 60 pairs with conflicting labels.
- Handover: 14 flat recordings, all Toyota HSR.
- ME-AD: 36 CSV columns against 24 documented.

---

## Chapter 5: Proposed Methodology

The full methodology is in `phase9_methodology.md`. Figures 4-7 summarise the workflow, preprocessing, features and evaluation.

### 5.1 Preprocessing and features

Each dataset is processed by its own module. Resultant force and torque:

$$|F|(t)=\sqrt{F_x^2+F_y^2+F_z^2}, \qquad |T|(t)=\sqrt{T_x^2+T_y^2+T_z^2} \tag{5.1}$$

Window statistics per signal $x_1..x_n$: mean $\bar{x}$, standard deviation, minimum, maximum and

$$\text{RMS}=\sqrt{\tfrac{1}{n}\textstyle\sum_i x_i^2}. \tag{5.2}$$

### 5.2 Leakage prevention

Overlap groups and nested CV (UCI); official partitions with freezing before test feature extraction (Handover); chronological or file-order group blocks (UR3, KUKA, AURSAD); whole recording settings held out (voraus-AD diagnosis); README cycle ranges (ME-AD); deduplication before splitting (AURSAD); exclusion of target-derived and time-dependent columns; preprocessing fitted on training rows only.

### 5.3 Model training and selection

**Algorithm 5.1: Phase 8A train-select-test (per dataset-task)**
```
Input: feature table with partition ∈ {train, val, test}, labels y
1. Verify partitions share no group; every class present in each partition
2. for each family f in {LogReg, RBF-SVM, RF, ET, HGB, KNN}:
3.     for each setting p in grid(f):
4.         M ← Pipeline(MedianImputer, StandardScaler, f(p)).fit(X_train, y_train)
5.         s ← macroF1(y_val, M.predict(X_val))
6. M* ← argmax s            (validation only)
7. save M*, its feature list and SHA-256          (freeze)
8. report macroF1, balanced accuracy, ROC-AUC on test ONCE
9. CI ← percentile bootstrap over test groups (500 resamples)
```

**Algorithm 5.2: UCI nested group-aware cross-validation**
```
for r in 1..5 (repeats):
    split groups into 5 outer folds
    for each outer fold k:
        inner 3-fold CV on outer-train groups → choose configuration c*
        fit c* on outer-train; predict outer-test fold k
pool outer predictions per repeat → metrics; average over repeats; group bootstrap CI
```

### 5.4 Anomaly detection

**Algorithm 5.3: Normal-only detector with fixed threshold**
```
P ← Pipeline(MedianImputer, StandardScaler).fit(X_train[normal])
D ← IsolationForest(300 trees).fit(P(X_train[normal]))
s(x) ← −D.score_samples(P(x))
τ ← 95th percentile of s(X_val[normal])
abnormal(x) ← s(x) > τ
```

### 5.5 Experimental severity index (UCI)

$$\text{ASI}=0.4\,\frac{\max_t|F|(t)}{60}+0.3\,\frac{\sum_t|F|(t)^2}{50000}+0.3\,\frac{\max_t|T|(t)}{15} \tag{5.3}$$

The index is dimensionless (uncalibrated counts) and is interpreted only relative to the task's normal records.

### 5.6 Explainability

Grouped permutation importance (drop in macro F1 when all features of a signal are permuted), impurity importance, TreeSHAP for tree models, and local occlusion per prediction.

### 5.7 Metrics

$$F1_c=\frac{2P_cR_c}{P_c+R_c},\quad \text{Macro F1}=\frac{1}{|\mathcal{C}|}\sum_{c}F1_c,\quad \text{BalAcc}=\frac{1}{|\mathcal{C}|}\sum_c R_c,\quad \text{FPR}=\frac{FP}{FP+TN} \tag{5.4}$$

---

## Chapter 6: System Architecture and Implementation

Figures 1, 2 and 13; final architecture in Figure 14.

**Table 6.1: Implementation layers.**

| Layer | Implementation |
|---|---|
| Data | `data/raw` (checksummed), `data/processed` per dataset |
| Pipelines | `preprocessing/`, `feature_engineering/`, `handover/`, `additional_datasets/` |
| Evaluation | `evaluation/`, `additional_datasets/evaluation.py`, `handover/final_evaluation.py` |
| Models | `models/saved/phase5`, `phase7` (frozen manifest), `phase8a` |
| Registry | `data/metadata/dataset_registry.json`, `model_manifest.json` |
| Serving | `health_monitoring/registry_interface.py` (MultiDatasetPredictionInterface), `unified_interface.py` |
| Application | `dashboard/` (Streamlit, Plotly) |
| Tests | `tests/` (577 passing) |

**Design rules:** one pipeline per dataset; models never combined across datasets; SHA-256 checked before every load; no fallback model; invalid input rejected with a reason; test data never used for selection.

**Tools:** Python, NumPy, pandas, scikit-learn 1.9.1, joblib, pyarrow, h5py, SHAP, Streamlit, Plotly, reportlab, pytest.

---

## Chapter 7: Experimental Results

Complete table: `phase9_consolidated_results.csv`; narrative: `phase9_consolidated_results.md`.

**Table 7.1: Classification (Figure 8).**

| Dataset / task | Evaluation | Accuracy | Macro F1 (95% CI) | Balanced acc. | Baseline macro F1 |
|---|---|---|---|---|---|
| UCI LP1 | nested CV | 0.968 | 0.968 (0.924-0.998) | 0.970 | 0.139 |
| UCI LP2 | nested CV | 0.609 | 0.486 (0.343-0.576) | 0.485 | 0.119 |
| UCI LP3 | nested CV | 0.753 | 0.667 (0.494-0.778) | 0.661 | 0.149 |
| UCI LP4 | nested CV | 0.956 | 0.948 (0.900-0.982) | 0.945 | 0.254 |
| UCI LP5 | nested CV | 0.738 | 0.733 (0.684-0.772) | 0.731 | 0.088 |
| Handover outcome (n=148) | held-out test | 0.500 | 0.487 (0.402-0.565) | 0.507 | 0.102 |
| UR3 grip lost | held-out test | 0.968 | 0.597 (0.513-0.688) | 0.569 | 0.493 |
| UR3 protective stop | held-out test | 0.951 | 0.756 (0.711-0.802) | 0.739 | 0.485 |
| voraus-AD diagnosis, unseen settings | held-out test | 0.368 | 0.300 (0.119-0.337) | 0.306 | 0.018 |
| KUKA contact | held-out test | 0.989 | 0.989 (0.984-0.993) | 0.989 | 0.221 |
| AURSAD screw diagnosis | held-out test | 0.567 | 0.494 (0.376-0.553) | 0.531 | 0.211 |

**Table 7.2: Anomaly detection, saved Isolation Forest (Figure 9).**

| Dataset / task | Precision | Recall | FPR | ROC-AUC |
|---|---|---|---|---|
| UCI LP1 / LP2 / LP4 / LP5 (OOF) | 0.988 / 0.942 / 0.981 / 0.980 | 0.994 / 0.919 / 0.978 / 0.829 | 0.038 / 0.080 / 0.075 / 0.045 | 1.000 / 0.990 / 0.998 / 0.984 |
| UR3 abnormal state | 0.109 | 0.106 | 0.080 | 0.583 |
| voraus-AD | 0.781 | 0.674 | 0.341 | 0.720 |
| AURSAD | 0.364 | 0.049 | 0.032 | 0.660 |
| ME-AD task 1 / 3 / 7 | 0.862 / 0.333 / 1.000 | 1.000 / 0.020 / 0.220 | 0.200 / 0.050 / 0.000 | 1.000 / 0.719 / 0.822 |

**Table 7.3: Generalisation (Figures 10, 11).**

| Experiment | Result |
|---|---|
| voraus-AD diagnosis, settings repeat vs unseen | 0.975 vs 0.300 macro F1 |
| Handover HSR→Kinova (no adaptation / normalised) | -0.395 / -0.399 vs within-Kinova 0.529 |
| Handover Kinova→HSR (no adaptation / normalised) | -0.241 / -0.147 vs within-HSR 0.518 |
| ME-AD unseen operations (tasks 2, 4, 5, 6) | ROC-AUC 0.067, 0.612, 0.433, 0.162 |
| UR3 vs UR3e normal joint current | domain ROC-AUC 0.998 |
| Cross-dataset failure transfer | NOT SUPPORTED (no shared robot or category) |

**Table 7.4: Top signals by permutation importance (Figure 12).**

| Task | Top signal (macro F1 drop) |
|---|---|
| AURSAD | TCP force (0.287) |
| Handover | torque magnitude (0.194) |
| voraus-AD unseen settings | supply voltage (0.186) |
| UR3 protective stop | Current_J2 (0.131) |
| UR3 grip lost | Current_J1 (0.154) |
| KUKA | joint 4 (0.132), joint 7 (0.131) |
| UCI LP2 / LP3 | lateral_force_mean (0.160 / 0.144) |

**Severity (UCI LP3):** Spearman 0.854 against the assumed position order; medians increase but means do not (moved 7.72, lost 7.47); bootstrap probability of increasing means 0.427.

---

## Chapter 8: Dashboard and Application

The Phase 8B dashboard (`streamlit run dashboard/app.py`) has 12 pages: System Overview, Dataset & Robot Selection, Failure Classification, Health Monitoring, Anomaly Detection, Severity Assessment, Explainable AI, Model Performance, Cross-Robot Analysis, Dataset Explorer, Sensor Visualisation and Prediction History.

- **Inputs:** CSV upload, manual entry, demonstration samples and permitted stored records. Demonstrations use training and validation records only.
- **Validation:** dataset identifier, platform, dimensions, feature order, missing values, file type and size.
- **Statuses:** NORMAL, ABNORMAL, WARNING, UNSUPPORTED INPUT, MODEL UNAVAILABLE, NOT EVALUATED.
- **What it does not show:** no unified health percentage is shown.
- **Exports:** per-prediction CSV, TXT and PDF reports with 13 sections; session history as CSV.
- **Testing:** 577 automated tests pass (re-run in Phase 10: 577 passed, 0 failed, 0 skipped). A Phase 10 live headless-Chrome run passed 33/33 checks covering all 12 pages, classification, anomaly detection, explainability, CSV/TXT/PDF and history exports, and invalid-input rejection (`reports/phase10_dashboard_validation.md`).

Screenshots are in `reports/figures/phase8b/` and `reports/figures/phase10/validation/`. All testing so far ran in Linux. **The dashboard has not yet been launched on the project's Windows 11 machine; that check is pending** (`reports/phase10_windows_setup_guide.md`).

---

## Chapter 9: Results and Discussion

Full discussion: `phase9_results_and_discussion.md`.

**Table 9.1: Research questions and outcomes.**

| RQ | Outcome |
|---|---|
| RQ1 | Every served classifier beats its majority baseline; four tasks remain below macro F1 0.5 |
| RQ2 | Large variation across datasets (0.300-0.989) and within UCI (0.486-0.968) |
| RQ3 | Supported: recording-setting hold-out lowers voraus-AD from 0.975 to 0.300 |
| RQ4 | Cross-robot generalisation rejected (all four CIs below zero) |
| RQ5 | Partially supported: strong on UCI and ME-AD task 1; weak on UR3 and AURSAD; fails on unseen operations |
| RQ6 | Clear dominant signals in AURSAD, Handover and voraus-AD; redundancy in UCI LP1 and LP4 |
| RQ7 | Supported: 16/16 scores reproduced; checksum-verified routing |

**Why performance varies.**
- *Signal strength:* collisions and obstructions vs subtle faults.
- *Sample size:* LP2 has 47 records.
- *Recording-condition dependence:* voraus-AD.
- *Robot and sensing differences:* Handover.
- *Temporal confounding:* ME-AD.
- *Class imbalance:* UR3 grip loss.

**Practical use.** The system is an offline, auditable diagnosis aid for recordings similar to its training data. It is not a field monitor for new robots, sessions or operations.

**Limitations.** Covered in `phase9_limitations_future_work.md`.

---

## Chapter 10: Conclusion and Future Scope

### 10.1 Conclusion

Seven heterogeneous public robot datasets were integrated through dataset-specific pipelines and evaluated with leakage-aware designs. Standard methods diagnose recorded failures well when failure signatures are strong and conditions match training. They degrade sharply when recording settings, operations or robots change. Evaluation design changed conclusions more than algorithm choice. The project contributes:
- a transparent comparative evaluation;
- quantified effects of leakage-aware design;
- documented data-quality findings in public datasets;
- a reproducible, integrity-checked prediction interface and dashboard.

It does not contribute a new algorithm, failure prognosis or cross-robot generalisation.

### 10.2 Future scope

- Domain adaptation and transfer learning [28].
- Temporal deep models and online detection [11, 29].
- Confidence calibration.
- Sensor calibration for meaningful severity.
- Run-to-failure data for forecasting and RUL.
- Live robot integration.
- One failure taxonomy recorded on several robots.

---

## References

All references were checked against publisher, DOI, repository or proceedings records on 2026-11-21. Numbering matches `phase9_research_paper.md`; the literature review uses the same numbers with an L prefix (L1–L29).

[1] L. Seabra Lopes, L. M. Camarinha-Matos, "Feature Transformation Strategies for a Robot Learning Problem," in *Feature Extraction, Construction and Selection*, Springer, 1998. doi:10.1007/978-1-4615-5725-8_23

[2] L. M. Camarinha-Matos, L. Seabra Lopes, J. Barata, "Integration and learning in supervision of flexible assembly systems," *IEEE Trans. Robot. Autom.*, 12:202-219, 1996.

[3] S. Thoduka, N. Hochgeschwender, J. Gall, P. G. Plöger, "A Multimodal Handover Failure Detection Dataset and Baselines," IEEE ICRA, 2024. arXiv:2402.18319

[4] J. T. Brockmann, M. Rudolph, B. Rosenhahn, B. Wandt, "The voraus-AD Dataset for Anomaly Detection in Robot Applications," *IEEE Trans. Robot.*, 40:438-451, 2024. doi:10.1109/TRO.2023.3332224

[5] B. Leporowski, D. Tola, C. Hansen, A. Iosifidis, "AURSAD: Universal Robot Screwdriving Anomaly Detection Dataset," arXiv:2102.01409, 2021.

[6] B. Leporowski, D. Tola, C. Hansen, A. Iosifidis, "Detecting Faults during Automatic Screwdriving: A Dataset and Use Case of Anomaly Detection for Automatic Screwdriving," arXiv:2107.01955, 2021.

[7] Z. Zhang, K. Qian, B. W. Schuller, D. Wollherr, "An Online Robot Collision Detection and Identification Scheme by Supervised Learning and Bayesian Decision Theory," *IEEE Trans. Autom. Sci. Eng.*, 18(3):1144-1156, 2021. doi:10.1109/TASE.2020.2997094

[8] M. Tyrovolas, K. Aliev, D. Antonelli, C. Stylios, "UR3 CobotOps" [dataset], UCI Machine Learning Repository, 2024. doi:10.24432/C5J891

[9] G. Giacomuzzo et al., "ME-AD: Progressive Robotics Anomaly Detection Dataset" [dataset], Zenodo, 2026. doi:10.5281/zenodo.20817531

[10] A. Inceoglu, E. E. Aksoy, A. C. Ak, S. Sariel, "FINO-Net: A Deep Multimodal Sensor Fusion Framework for Manipulation Failure Detection," IEEE/RSJ IROS, pp. 6841-6847, 2021. doi:10.1109/IROS51168.2021.9636455

[11] D. Park, Y. Hoshi, C. C. Kemp, "A Multimodal Anomaly Detector for Robot-Assisted Feeding Using an LSTM-Based Variational Autoencoder," *IEEE Robot. Autom. Lett.*, 3(3):1544-1551, 2018.

[12] S. Haddadin, A. De Luca, A. Albu-Schäffer, "Robot Collisions: A Survey on Detection, Isolation, and Identification," *IEEE Trans. Robot.*, 33(6):1292-1312, 2017. doi:10.1109/TRO.2017.2723903

[13] N. Grambow et al., "Anomaly Detection for Generic Failure Monitoring in Robotic Assembly, Screwing and Manipulation," *IEEE Robot. Autom. Lett.*, 2026. doi:10.1109/LRA.2026.3664647

[14] G. Qiao, B. A. Weiss, "Advancing Measurement Science to Assess Monitoring, Diagnostics, and Prognostics for Manufacturing Robotics," *Int. J. Progn. Health Manag.*, 2016.

[15] A. K. S. Jardine, D. Lin, D. Banjevic, "A review on machinery diagnostics and prognostics implementing condition-based maintenance," *Mech. Syst. Signal Process.*, 20(7):1483-1510, 2006. doi:10.1016/j.ymssp.2005.09.012

[16] Y. Lei et al., "Applications of machine learning to machine fault diagnosis: A review and roadmap," *Mech. Syst. Signal Process.*, 138:106587, 2020. doi:10.1016/j.ymssp.2019.106587

[17] F. T. Liu, K. M. Ting, Z.-H. Zhou, "Isolation Forest," IEEE ICDM, pp. 413-422, 2008. doi:10.1109/ICDM.2008.17

[18] B. Schölkopf et al., "Estimating the Support of a High-Dimensional Distribution," *Neural Comput.*, 13(7):1443-1471, 2001. doi:10.1162/089976601750264965

[19] V. Chandola, A. Banerjee, V. Kumar, "Anomaly Detection: A Survey," *ACM Comput. Surv.*, 41(3):15, 2009. doi:10.1145/1541880.1541882

[20] L. Breiman, "Random Forests," *Mach. Learn.*, 45:5-32, 2001. doi:10.1023/A:1010933404324

[21] P. Geurts, D. Ernst, L. Wehenkel, "Extremely Randomized Trees," *Mach. Learn.*, 63:3-42, 2006. doi:10.1007/s10994-006-6226-1

[22] S. M. Lundberg, S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," NeurIPS 30, pp. 4765-4774, 2017.

[23] S. Anjomshoae, A. Najjar, D. Calvaresi, K. Främling, "Explainable Agents and Robots: Results from a Systematic Literature Review," AAMAS, pp. 1078-1088, 2019.

[24] S. Kaufman, S. Rosset, C. Perlich, O. Stitelman, "Leakage in data mining: Formulation, detection, and avoidance," *ACM Trans. Knowl. Discov. Data*, 2012. doi:10.1145/2382577.2382579

[25] S. Varma, R. Simon, "Bias in error estimation when using cross-validation for model selection," *BMC Bioinformatics*, 7:91, 2006. doi:10.1186/1471-2105-7-91

[26] G. C. Cawley, N. L. C. Talbot, "On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation," *JMLR*, 11:2079-2107, 2010.

[27] S. Kapoor, A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, 4(9):100804, 2023. doi:10.1016/j.patter.2023.100804

[28] G. Wilson, D. J. Cook, "A Survey of Unsupervised Deep Domain Adaptation," *ACM Trans. Intell. Syst. Technol.*, 11(5):51, 2020. doi:10.1145/3400066

[29] H. Ismail Fawaz et al., "Deep learning for time series classification: a review," *Data Min. Knowl. Discov.*, 33(4):917-963, 2019. doi:10.1007/s10618-019-00619-1

## Appendix: Document map

| Document | Content |
|---|---|
| `phase9_research_audit.md` | What is implemented, validated, experimental, unsupported |
| `phase9_problem_statement.md`, `phase9_research_objectives.md`, `phase9_research_questions.md` | Problem, objectives, RQs |
| `phase9_literature_review.md`, `phase9_literature_comparison.csv` | Literature |
| `phase9_research_gap.md`, `phase9_research_contributions.md` | Gap and contributions |
| `phase9_consolidated_results.md/.csv` | All results |
| `phase9_methodology.md`, `phase9_results_and_discussion.md`, `phase9_limitations_future_work.md` | Chapters |
| `phase9_figures.md`, `figures/phase9/` | 13 figures |
| `phase9_research_paper.md` | Paper draft |
| `phase9_viva_questions.md` | Viva preparation |
| `phase9_consistency_audit.md` | Final checks |


---

## Phase 10 review log

Reviewed on 2026-11-22 against the Phase 10 checklist: title, abstract, introduction, problem statement, objectives, literature review, research gap, methodology, dataset description, algorithms, experimental results, discussion, conclusion, limitations, future work and references. Grammar, numbering, equations, table and figure references and citations were also checked.

**Changes made (wording and structure only):**
1. Added a note at the top saying this is the reviewed copy and the original is preserved.
2. Numbered the objectives table (Table 3.1).
3. Numbered the implementation table (Table 6.1) and referenced the Phase 10 architecture figure (Figure 14).
4. Numbered the research-question table (Table 9.1).
5. Updated the Chapter 8 testing paragraph with the Phase 10 validation evidence, and kept the statement that Windows 11 validation is pending.
6. Replaced the pointer to another file with the full 29-entry reference list (copied verbatim from the Phase 9 paper), so the report stands alone.
7. Added a list of figures (with file paths) and a list of tables.

**Checked and left unchanged:**
- The title, abstract, objectives, research questions, methodology and every number. All key numbers match their source files (`reports/phase10_final_results_verification.md`, 21/21).
- Equations 5.1–5.4 are numbered consecutively and consistent with the code descriptions.
- Tables 4.1 and 7.1–7.4 were already numbered and referenced. Figures 3–13 are referenced in the text, and Figures 1–2 and 13 in Chapter 6.
- Citations [1]–[29] all resolve to the reference list.
- Limitations and the "no prognosis" statement (§3.2, Chapter 9, §10.1) are intact.

**Not changed, noted for the student:**
- The B.Tech cover page (student name, register number, guide, department, college, declaration and certificate pages) is not in this Markdown file. Add it in the college's required format.
- If the college requires a word-processor file, convert this Markdown to .docx or PDF and check the equation rendering after conversion.
