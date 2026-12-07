# Comparative Machine Learning-Based Robot Failure Diagnosis Across Heterogeneous Robotic Datasets: A Leakage-Aware Evaluation

*Draft research paper (B.Tech project, Phase 9). Not submitted; no acceptance or novelty certification is claimed.*

**Title choice.** The second suggested title was selected, with a subtitle. The first suggested title ("An Intelligent Multi-Dataset Machine Learning Framework for Robot Failure Diagnosis, Anomaly Detection and Explainable Health Monitoring") implies a single framework that learns across datasets and validated health monitoring. Neither is supported: models are dataset-specific, and no unified health score was validated.

---

## Abstract

Machine-learning studies of robot failures usually evaluate one dataset, one robot and one protocol, so it is hard to tell how much of a reported result reflects the method and how much reflects the evaluation design. We evaluate standard classifiers (Random Forest, Extra Trees, Gradient Boosting, Histogram Gradient Boosting, Logistic Regression) and anomaly detectors (Isolation Forest, One-Class SVM, Mahalanobis distance) on seven public datasets recorded on seven named robot platforms plus one unnamed platform. The datasets are UCI Robot Execution Failures, Handover Failure Detection, UR3 CobotOps, voraus-AD, KUKA LWR4+ joint-torque collisions, AURSAD and ME-AD. Each dataset keeps its own preprocessing and features. Evaluation is leakage-aware: overlap-grouped nested cross-validation, official or group-blocked partitions, deduplication before splitting, recording settings held out, and detector thresholds fixed on normal validation data. Macro F1 ranges from 0.300 to 0.989 across tasks. Holding out whole recording settings lowers voraus-AD diagnosis from macro F1 0.975 to 0.300. Transferring Handover models between robots lowers macro F1 by 0.147-0.399, with all confidence intervals below zero. ME-AD detectors reach ROC-AUC 1.000 on seen operations but 0.067-0.612 on unseen ones. Our audits also found 964 AURSAD recordings in exact duplicate pairs (60 with conflicting labels). All models are served through a checksum-verified, dataset-specific prediction interface and dashboard that reproduces every reported score. The results show that evaluation design affects conclusions more than algorithm choice, and that standard methods diagnose recorded failures well only under matching recording conditions. The work addresses diagnosis of recorded executions, not failure prognosis.

**Keywords:** robot failure diagnosis; anomaly detection; data leakage; domain shift; cross-robot generalisation; explainable machine learning; condition monitoring.

---

## 1. Introduction

Robots in assembly, logistics and human-robot collaboration fail through collisions, obstructions, lost parts, failed handovers, faulty screwdriving and actuator degradation. Data-driven fault diagnosis promises to recognise such events from sensor signals [15, 16]. Public datasets now exist for several platforms and tasks [1, 3, 4, 5, 7, 8, 9]. However, each is evaluated separately with its own protocol. Research on leakage and selection bias shows that protocol choices can inflate results [24-27].

This paper asks how standard ML methods perform on heterogeneous robot failure datasets when evaluation is designed to prevent leakage, and how they behave when recording settings, operations or robots change. We do not propose a new algorithm. We contribute a side-by-side evaluation, quantified effects of evaluation design, documented data-quality findings, and a reproducible serving architecture.

## 2. Problem statement

Given recorded executions from heterogeneous public datasets, (i) diagnose the failure category of each execution, (ii) detect abnormal executions using models trained on normal data only, (iii) measure how results change under realistic shifts, and (iv) serve the validated models safely. Each dataset has its own sensors (15x6 wrist force/torque counts to 130 controller signals), labels and partition structure. Forecasting failures and remaining useful life are out of scope because no dataset provides run-to-failure labels.

## 3. Literature review

**Failure diagnosis.** Seabra Lopes and Camarinha-Matos learned failure-diagnosis models for robotized pick-and-place and showed the importance of feature transformation [1, 2]; their data form the UCI benchmark. Reviews of intelligent fault diagnosis identify transfer across conditions as a key open problem [16] and separate diagnostics from prognostics [15].

**Manipulation and handover failures.** Thoduka et al. released a handover dataset with human-caused failures and video baselines [3]. FINO-Net fuses RGB, depth and audio and reports 98.60% detection accuracy on 229 manipulations [10].

**Collisions.** Haddadin et al. survey model-based collision detection with proprioceptive sensors [12]. Zhang et al. report collision detection and classification within 20 ms at 99.6% accuracy on KUKA LWR4+ joint torques [7].

**Anomaly detection.** voraus-AD provides 12 anomaly types for semi-supervised detection, with the MVT-Flow baseline [4]. An LSTM-VAE reached AUC 0.8710 on 1555 robot-assisted feeding executions [11]. AURSAD [5, 6], UR3 CobotOps [8] and ME-AD [9] add screwdriving, cobot operation and progressive actuator degradation. Grambow et al. found that autoencoder detectors missed subtle polishing failures across tasks [13]. The method references are Isolation Forest, One-Class SVM and the anomaly detection survey [17-19].

**Evaluation validity and explanation.** Leakage is common and can reverse conclusions [24, 27]. Tuned cross-validation is biased, and nested CV is nearly unbiased [25]. Selection over-fitting rivals the differences between algorithms [26]. SHAP gives additive attributions [22], but explainable robotics is often unevaluated [23]. Domain adaptation [28] and deep temporal classification [29] are relevant future directions.

## 4. Research gap

Among the sources reviewed, robot failure datasets are evaluated one at a time. Group- or session-aware splits, fixed-threshold detector operating points, and explicit tests across recording settings, operations and robots are not reported together for these datasets. We provide such an evaluation for seven datasets. This review cannot exclude similar work outside the sources examined.

## 5. Research objectives

O1 diagnose recorded failures with standard classifiers; O2 integrate heterogeneous datasets; O3 compare algorithm families; O4 evaluate normal-only anomaly detection; O5 test an experimental abnormality index; O6 describe model dependence; O7 measure generalisation under shift; O8 build a unified prediction interface; O9 provide a monitoring dashboard. Status per objective is in `phase9_research_objectives.md`. Objectives O1, O2, O6, O8 and O9 are achieved; O3, O4 and O7 partially; O5 remains experimental.

## 6. Proposed architecture

Each dataset is processed by its own module and registered in a JSON registry with platform, sensors, tasks, model path, SHA-256 and validation method (Fig. 1, Fig. 2). A `MultiDatasetPredictionInterface` routes each request to exactly one registered pipeline. It verifies the model checksum, validates input schema and feature order, and returns the prediction with a local occlusion explanation. A Streamlit dashboard (Fig. 13) exposes predictions and saved results. No model is shared across datasets and no fallback model exists.

## 7. Dataset descriptions

| Dataset | Platform | Signals | Observations | Labels |
|---|---|---|---|---|
| UCI [1] | not named | wrist F/T, 15x6 counts | 461 windows (5 tasks) | LP1-LP5 classes |
| Handover [3] | Toyota HSR, Kinova Gen3 | 6-channel wrench | 575 trials | 4 outcomes |
| UR3 CobotOps [8] | UR3 | joint current/speed, ~1 Hz | 7355 rows | grip lost; protective stop |
| voraus-AD [4] | Yu-Cobot | 130 controller signals | 2122 samples | normal + 12 anomalies |
| KUKA LWR4+ [7] | KUKA LWR4+ | 7 joint torques, 1 kHz | 28641 windows | free, intentional, accidental |
| AURSAD [5] | UR3e + screwdriver | 21 signals, 100 Hz | 1500 recordings (deduplicated) | normal + 3 faults |
| ME-AD [9] | Mitsubishi RV-7FM | joint torque/vel./acc. | 120 cycles per task | healthy / faulty |

## 8. Methodology

**Preprocessing (Fig. 5).** UCI records are linked into overlap groups (shared hashes, reordered rows, shared or time-shifted row runs), and two conflicting duplicates are quarantined. 14 flat Handover recordings are excluded by a label-free rule. AURSAD is deduplicated before splitting (2042 → 1500). Time-dependent and target-derived columns are excluded (UR3 temperatures, voraus program state, AURSAD screwdriver registers, undocumented ME-AD columns).

**Features (Fig. 6).** UCI uses statistical, resultant-based and temporal features (combined 122), with names corrected so they do not imply calibrated physics. Handover uses 130 wrench features after removing length-dependent integrals. Phase 8A datasets use per-window or per-recording mean, std, min, max and RMS (plus position-invariant statistics for KUKA and rolling statistics for UR3).

**Partitions and selection (Fig. 4, Fig. 7).** UCI uses repeated nested group-aware CV (5x5 outer folds, 3-fold inner). Handover uses official partitions with the model frozen before test feature extraction. UR3, AURSAD and KUKA use group blocks (60/20/20). voraus-AD diagnosis holds out whole recording settings per class. ME-AD follows the official task protocol. Phase 8A compares six model families with small fixed grids, selected by validation macro F1 and tested once.

**Anomaly detection.** Detectors are trained on normal training data, with the threshold $\tau = Q_{0.95}$ of normal validation scores. Isolation Forest is fixed in advance as the reported detector; One-Class SVM and Mahalanobis are reported for comparison.

**Severity (UCI only).** $\text{ASI} = 0.4\max_t|F|/60 + 0.3\sum_t|F|^2/50000 + 0.3\max_t|T|/15$ on uncalibrated counts, tested for ordinal agreement with LP3 part-position classes.

**Explanation.** Grouped permutation importance on held-out folds (UCI) or validation data (others), impurity importance and TreeSHAP for tree models, and local occlusion per prediction.

**Metrics.** Macro F1 (primary), balanced accuracy, weighted F1, accuracy, precision, recall, ROC-AUC, FPR, FNR, PR-AUC; 95% CIs by group bootstrap.

## 9. Experimental setup

Python with scikit-learn 1.9.1; seed 42; Isolation Forest with 300 trees; Random Forest and Extra Trees with 300 trees (Phase 8A); Histogram Gradient Boosting with max depth 4 and 200 iterations (Phase 8A). All models and results are frozen. Phase 8A scores were reproduced 16/16 from saved models. The full suite of 577 automated tests passes.

## 10. Results

**Classification (Table 1, Fig. 8).**

| Task | Design | Macro F1 (95% CI) | Majority baseline |
|---|---|---|---|
| UCI LP1 / LP2 / LP3 / LP4 / LP5 | nested CV | 0.968 / 0.486 / 0.667 / 0.948 / 0.733 | 0.139 / 0.119 / 0.149 / 0.254 / 0.088 |
| Handover outcome (n=148) | held-out test | 0.487 (0.402-0.565); accuracy 0.500 | 0.102 |
| UR3 grip loss / protective stop | held-out test | 0.597 (0.513-0.688) / 0.756 (0.711-0.802) | 0.493 / 0.485 |
| voraus-AD diagnosis, unseen settings | held-out test | 0.300 (0.119-0.337) | 0.018 |
| KUKA contact | held-out test | 0.989 (0.984-0.993) | 0.221 |
| AURSAD screw diagnosis | held-out test | 0.494 (0.376-0.553) | 0.211 |

**Anomaly detection (Fig. 9).** The saved Isolation Forest reaches ROC-AUC 0.984-1.000 on UCI LP1/2/4/5 with FPR ≤ 0.080. Other results: UR3 0.583 (recall 0.106); voraus-AD 0.720 (recall 0.674, FPR 0.341); AURSAD 0.660 (recall 0.049); ME-AD tasks 1/3/7 1.000/0.719/0.822 (recall 1.000/0.020/0.220).

**Shift (Fig. 10, Fig. 11).** voraus-AD macro F1 is 0.975 with repeated settings and 0.300 with unseen settings. Handover cross-robot differences are -0.395 and -0.399 (HSR→Kinova) and -0.241 and -0.147 (Kinova→HSR), all with CIs below zero. ME-AD unseen operations reach ROC-AUC 0.067-0.612. UR3 vs UR3e normal joint currents are separable with domain ROC-AUC 0.998.

**Explanation (Fig. 12).** Top signals: AURSAD TCP force (macro F1 drop 0.287); Handover torque magnitude (0.194); voraus-AD supply voltage (0.186); KUKA joints 4 and 7 (0.132, 0.131).

## 11. Discussion

**Evaluation design dominates.** Holding out recording settings reduces voraus-AD diagnosis by a factor of three. Deduplicating AURSAD changed a preliminary 0.538 to 0.494. On UCI, exact-hash grouping let linked records cross 423 of 500 splits. Its effect on scores was within fold variation, but the defect was real. Across tasks, the choice of algorithm family mattered less than these design decisions, and selection varied across folds.

**Where methods work.** Tasks with large, consistent sensor deviations under matched conditions score high: UCI LP1/LP4, KUKA contacts and UR3 protective stops. KUKA's 0.989 agrees with [7], but it is probably optimistic because sessions are unknown.

**Where they fail.** Diagnosis across sessions (voraus-AD), subtle faults (AURSAD damaged screw, voraus can weight), human-induced handover outcomes from wrench alone, and transfer across robots or operations. The voraus top signal, supply voltage, suggests that session conditions rather than fault physics may drive part of the in-session accuracy. ME-AD task 1 separates healthy from faulty cycles equally well on joints unrelated to the fault, so drift and fault are confounded.

**Detectors.** A good ROC-AUC does not guarantee a usable fixed threshold (AURSAD, ME-AD task 3). This agrees with [13] that subtle failures are missed.

**Severity.** The index orders LP3 classes by rank (Spearman 0.854), but group means are not monotonic and the constants are undocumented. It remains experimental.

## 12. Limitations

Small or single-set-up datasets; incompatible sensors and labels; uncalibrated or undocumented units; robot and sensing confounded in the only cross-robot test; residual session leakage risk (UCI, KUKA); uncalibrated confidences; summary-statistic features; mostly single-seed fits; no pre-failure time series, RUL or live hardware.

## 13. Future work

Domain adaptation and transfer learning for cross-robot and cross-setting shift [28]; temporal deep models and online detection [11, 29]; confidence calibration; sensor calibration for physically meaningful severity; run-to-failure data for forecasting; live robot integration; recording one failure taxonomy on several robots.

## 14. Conclusion

On seven heterogeneous public robot datasets, standard ML methods diagnose recorded failures well only when the failure signature is strong and test conditions match training. Leakage-aware design, especially holding out recording settings, reveals large drops that naive splits hide. Cross-robot and cross-operation generalisation was not achieved. The dataset-specific, integrity-checked prediction interface and dashboard make every result reproducible. The work supports diagnosis of recorded executions. It does not support failure prognosis.

## References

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

*Figures: `reports/figures/phase9/fig01`-`fig13`. Data: `reports/phase9_consolidated_results.csv`.*
