# Evaluation Design Matters More Than the Algorithm: A Leakage-Aware, Uncertainty-Aware Study of Robot Failure Diagnosis on Seven Public Datasets

*Superseded by the LaTeX paper `paper/main.pdf` (Phase 12), which adds Holm-corrected significance tests and a threats-to-validity section. Kept as the Markdown draft. Draft for a student conference or workshop submission (Phase 11). Author names and affiliations to be added. Numbers are taken from `reports/phase9_consolidated_results.csv` and `reports/phase11_artifacts/`.*

## Abstract

Published robot-failure datasets are usually evaluated one at a time, each under its own protocol, so it is hard to know how far reported scores transfer. We evaluate classical machine learning for **diagnosing recorded robot execution failures** on seven public datasets covering eight robot platforms. We use leakage-aware splits: group-aware nested cross-validation, locked test partitions, held-out recording settings and operations, and removal of 964 duplicated AURSAD recordings.

Served classifiers reach macro F1 from 0.300 to 0.989. Evaluation design changes conclusions more than algorithm choice: voraus-AD diagnosis falls from 0.975 to 0.300 when recording settings are held out, and Isolation Forest detectors on ME-AD fall to ROC-AUC 0.067–0.612 on unseen operations.

We then address four practical gaps:
1. **Cross-robot transfer.** On a two-robot handover dataset, zero-label transfer loses 0.15–0.40 macro F1. About 32 labelled target trials recover most of the loss (0.134 → 0.492, against 0.529 for the within-robot model), whereas CORAL helps only without target labels.
2. **Raw-signal models.** On the UCI windows, MiniRocket and MultiRocket do not beat physics-informed features; no task improved, and after Holm correction only LP3 with MultiRocket is significantly worse.
3. **Uncertainty.** Temperature scaling reduces calibration error for five of six classifiers (four significantly after Holm correction). Standard conformal sets reach about 90% overall coverage while covering the rare failure class only 3–6% of the time; class-conditional sets restore 67–83%.
4. **Commissioning data.** A small sample from the new condition fixes most shift failures: 50 labelled samples lift voraus-AD from 0.300 to 0.763, and re-standardising detectors with 2–10 unlabelled healthy cycles lifts unseen ME-AD operations from 0.067–0.612 to 0.75–1.00.

All code, frozen models with checksums, a 14-page dashboard and an automated test suite are released.

## 1. Introduction

Machine learning for robot failure diagnosis is commonly reported with high accuracy on a single dataset [3, 4, 7]. However, leakage and selection bias can inflate such numbers [24–27], and models rarely face the conditions they will meet in use: new recording settings, new operations or a new robot.

We ask three questions:
- how classical models perform across heterogeneous robot datasets under one strict evaluation discipline;
- how much each kind of shift costs;
- what a practitioner can do about it: label a little target data, align domains, use raw-signal models, or at least know when the model is unsure.

We study **diagnosis** of failures in recorded data. We do not claim prognosis, live monitoring, validated damage estimation or cross-robot generalisation.

## 2. Data and protocol

We use seven datasets: UCI Robot Execution Failures [1, 2], Handover Failure Detection with Toyota HSR and Kinova Gen3 [3], UR3 CobotOps [8], voraus-AD [4], KUKA LWR4+ collisions [7], AURSAD [5, 6] and ME-AD [9]. Together they give 11 classification and 6 anomaly-detection tasks.

Each dataset keeps its own pipeline:
- statistical and physics-informed features (39–650 per task);
- preprocessing fitted on training rows only;
- splits by group, trial, cycle block, recording setting or operation before any fitting.

UCI uses 5 × 5 repeated nested group-aware cross-validation with overlap groups. The other datasets use train, validation and test partitions, with the model chosen on validation macro F1 and frozen (SHA-256) before a single test evaluation. Detectors are Isolation Forests [17] trained on normal data, with the threshold at the 95th percentile of normal validation scores. 95% confidence intervals come from group or trial bootstraps.

## 3. Baseline results (Phases 5–8)

Served classifiers score macro F1 from 0.300 (voraus-AD, unseen settings) to 0.989 (KUKA). UCI LP1 scores 0.968 and LP4 0.948, while LP2 scores 0.486. The Handover test result is 0.487 (CI 0.402–0.565, n = 148). Every model beats its majority baseline.

Three findings concern the evaluation itself:
- voraus-AD scores 0.975 when settings repeat between training and test, but 0.300 when they do not;
- 964 AURSAD recordings form exact duplicate pairs (60 with conflicting labels), and removing them lowered macro F1 from 0.538 to 0.494;
- ME-AD detectors that are perfect on seen operations (ROC-AUC 1.000) fail on unseen operations (0.067–0.612).

## 4. How much target data does a new robot need?

We transfer Handover models between robots, keeping the frozen Phase 7 classifier settings and adding k labelled target trials (10 stratified samples per k). We compare four approaches: target-only, pooled, per-robot-scaled and CORAL [30] (Figure 15).

**HSR → Kinova:**
- Zero-label pooled transfer scores 0.134.
- With 16 and 32 Kinova trials the pooled model reaches 0.416 and 0.492 (CI 0.384–0.580), approaching the within-Kinova model (0.529, 61 trials).
- With all 61 Kinova trials plus the HSR data it reaches 0.572 (CI 0.421–0.695). This is not significantly better.
- CORAL is the best zero-label option (0.237), but it is worse than pooling once labels exist.

**Kinova → HSR:** per-robot scaling with 8 labelled HSR trials reaches 0.457 (CI 0.382–0.526), against 0.518 within-HSR.

The practical message is that a few dozen labelled trials on the new robot are worth more than unsupervised alignment. Zero-label generalisation was still not achieved.

## 5. Do raw-signal models help?

On UCI, MiniRocket [31] and MultiRocket [32] use the identical outer folds. The ridge penalty is tuned only inside outer-training sets. Paired group-bootstrap differences against the feature-based nested models are (Figure 16):

| Task | MiniRocket | MultiRocket |
|---|---|---|
| LP1 | −0.050 | −0.030 |
| LP2 | +0.053 (not significant) | +0.002 |
| LP3 | −0.206 | −0.216 |
| LP4 | −0.032 | −0.066 |
| LP5 | −0.061 | −0.058 |

For short, low-sample windows, compact physics-informed features remain the better choice. This experiment does not cover the long Handover and voraus-AD recordings.

## 6. Calibrated confidence and prediction sets

Temperature scaling [33] was fitted on validation predictions of the six frozen classifiers that have held-out data. It reduced test expected calibration error (ECE) for five of them (Figure 17), for example Handover 0.242 → 0.090, AURSAD 0.261 → 0.076 and KUKA 0.083 → 0.014. The predicted class never changes.

We then built split-conformal prediction sets [34, 35] at 90%:
- **Standard sets reached 0.81–0.90 overall coverage, but covered the rare failure class for only 5.5% (UR3 grip lost) and 2.8% (protective stop) of failure rows.**
- Class-conditional (Mondrian) sets raised worst-class coverage to 0.673 and 0.833.

Under shift, the method shows its own limits. For voraus-AD with unseen settings, calibration on validation settings increased ECE (0.144 → 0.226). Standard sets contained 8.6 of 10 classes, which signals that the model cannot decide. Class-conditional coverage fell to 0.732, and one class was never covered.

We recommend reporting class-conditional coverage for any robot-failure classifier with rare failure classes.

## 7. From scores to events

Replaying recorded UR3 cycles row by row (about 1 Hz) through the frozen models gives event-level metrics on chronologically later test cycles (Figure 18):
- protective-stop events: 72.5% detected, median latency 0 s, 5.7 false alarms per hour;
- grip-loss events: only 25% detected (88% on validation cycles);
- the unsupervised abnormal-state detector: 20% of events detected with 67 false alarms per hour.

Event-level evaluation therefore exposes weaknesses that row-level macro F1 (0.597 for grip lost) does not.

## 7b. A small commissioning sample fixes most shift failures

**voraus-AD.** We add k labelled samples per class from the held-out settings to the training data and refit the frozen configuration, scoring the remaining samples (10 seeds). Macro F1 rises from 0.300 (k = 0, reproducing the frozen model) to 0.492 with 20 samples and to 0.763 (range 0.730–0.821) with 50.

**ME-AD.** We re-standardise the frozen Isolation Forest with the first k healthy cycles of the unseen operation; no fault labels are used. ROC-AUC on the remaining cycles rises:
- from 0.162 to 0.705 (task 6) and from 0.067 to 1.000 (task 2) with k = 2;
- from 0.433 to 0.787 (task 5) with k = 5;
- to 0.75–1.00 on all four unseen-operation tasks with k = 10 (Figure 19).

Because ME-AD faults are the late cycles of a degradation sequence, part of this separation may reflect drift along the sequence. A short commissioning recording on the new setting or operation is therefore the most effective single remedy we found.

## 8. Limitations

- No dataset supports failure prognosis or remaining-useful-life estimation.
- All analysis is offline.
- Cross-robot evaluation uses one dataset, with only 54 Kinova test trials.
- The Phase 11 experiments score test partitions already used once in earlier phases. All Phase 11 choices were fixed in code before scoring, but they remain secondary analyses.
- Validation data used for calibration were also used for model selection.
- The UCI severity index is experimental and uncalibrated; we propose an anomaly-score percentile against held-out normal data instead.

## 9. Conclusion

Across seven robot datasets, the way the data are split and checked changed the conclusions more than the algorithm did. Practical improvements came from simple, well-evaluated steps:
- a few dozen labelled trials on a new robot, and a short commissioning sample for new settings or operations;
- calibrated, class-conditional prediction sets that admit uncertainty;
- event-level replay metrics.

Exotic models did not help.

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

[30] B. Sun, J. Feng, K. Saenko, "Return of Frustratingly Easy Domain Adaptation," AAAI, pp. 2058-2065, 2016. doi:10.1609/aaai.v30i1.10306

[31] A. Dempster, D. F. Schmidt, G. I. Webb, "MiniRocket: A Very Fast (Almost) Deterministic Transform for Time Series Classification," ACM SIGKDD, pp. 248-257, 2021. doi:10.1145/3447548.3467231

[32] C. W. Tan, A. Dempster, C. Bergmeir, G. I. Webb, "MultiRocket: multiple pooling operators and transformations for fast and effective time series classification," *Data Min. Knowl. Discov.*, 36(5):1623-1646, 2022. doi:10.1007/s10618-022-00844-1

[33] C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger, "On Calibration of Modern Neural Networks," ICML, PMLR 70:1321-1330, 2017.

[34] V. Vovk, A. Gammerman, G. Shafer, *Algorithmic Learning in a Random World*, Springer, 2005. doi:10.1007/b106715

[35] A. N. Angelopoulos, S. Bates, "Conformal Prediction: A Gentle Introduction," *Found. Trends Mach. Learn.*, 16(4):494-591, 2023. doi:10.1561/2200000101
*Figures: `reports/figures/phase9/fig01`–`fig13`, `reports/figures/phase11/fig15`–`fig19`. All references [1]–[29] were verified in Phase 9; [30]–[35] were checked against publisher or DOI records on 2026-12-02.*
