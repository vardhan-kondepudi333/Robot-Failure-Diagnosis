# Phase 9 Viva and Demonstration Preparation

## Part A. Talking points (about 1-2 minutes each)

1. **Introduction.** "I evaluated standard machine-learning methods for diagnosing and detecting failures in recorded robot executions across seven public datasets. I served them through a dataset-specific prediction interface and a 12-page dashboard. The emphasis is on honest, leakage-aware evaluation."
2. **Problem statement.** Robot failure datasets differ in sensors, labels and protocols, and reported results depend heavily on how data are split. How well do standard methods diagnose recorded failures, and how do results change when recording settings, operations or robots change?
3. **Motivation.** Failures cost downtime and can endanger people. Many published ML results are inflated by leakage [24, 27]. A careful comparative study is useful and achievable at B.Tech level.
4. **Research gap.** Among the sources reviewed, these datasets are evaluated one at a time, without leakage-aware partitions, fixed-threshold detector operating points and shift tests reported together.
5. **Objectives.** O1-O9 (diagnosis, integration, comparison, anomaly detection, experimental severity, explanation, generalisation, unified interface, dashboard). O5 remains experimental; generalisation was evaluated but not achieved.
6. **Dataset selection.** UCI and Handover first; then 14 candidates screened for robot type, sensors, labels, licence and access; 5 integrated.
7. **Algorithm selection.** Standard, well-understood tabular methods suit small datasets of summary features: tree ensembles, boosting, logistic regression, SVM, KNN; Isolation Forest for detection. No new algorithm is claimed.
8. **Architecture.** One pipeline per dataset → registry with SHA-256 → MultiDatasetPredictionInterface → dashboard. No model is shared across datasets; no fallback model.
9. **Methodology.** Overlap-grouped nested CV (UCI); official partitions (Handover); group blocks (UR3, KUKA, AURSAD); setting hold-out (voraus); README cycles (ME-AD); thresholds fixed on normal validation data; one test evaluation.
10. **Results.** Macro F1 0.300-0.989; Handover 0.487 / 0.500 / 148; voraus unseen 0.300; detectors strong on UCI, weak on UR3 and AURSAD, failing on unseen ME-AD operations.
11. **Contributions.** Leakage-aware comparative evaluation; quantified design effects (0.975 → 0.300; cross-robot -0.147 to -0.399); data-quality findings; reproducible serving architecture.
12. **Limitations.** Small single-set-up datasets, heterogeneous sensors and labels, uncalibrated units, confounded cross-robot test, uncalibrated confidence, experimental severity, no pre-failure data, no RUL, no live hardware.
13. **Future scope.** Domain adaptation, temporal deep models, online detection, calibration, run-to-failure data, live integration.

**Demonstration order (about 8 minutes):**
1. System Overview: counts and dataset cards.
2. Failure Classification: UCI LP1 demonstration sample, then a CSV upload, then an invalid CSV (rejected).
3. Health Monitoring: AURSAD with classifier and detector.
4. Anomaly Detection: voraus-AD gauge.
5. Severity: UCI with its formula.
6. Model Performance: voraus known vs unseen.
7. Cross-Robot Analysis.
8. Prediction History: export.

## Part B. Viva questions and answers

### Project and motivation

**1. What is your project about, in one sentence?**
A leakage-aware comparison of standard ML methods for diagnosing and detecting failures in recorded robot executions across seven public datasets, served through a dataset-specific prediction interface and dashboard.

**2. Why did you change the title from "failure prognosis"?**
Prognosis means predicting future failure or remaining useful life. None of my datasets has pre-failure time series with run-to-failure labels: UCI windows are recorded after failure, and the others are completed episodes or concurrent flags. Claiming prognosis would be unsupported.

**3. Why use multiple datasets?**
A single dataset shows performance for one robot, one sensor set and one protocol. Seven datasets show how results vary with task, sensors and evaluation design, and let me test generalisation where the data allow.

**4. Why not combine all datasets into one model?**
Their sensors, units, sampling rates and failure labels are incompatible, and no failure category is shared across robots. A merged model would learn dataset identity, not failure. Even UR3 and UR3e joint currents are separable with domain ROC-AUC 0.998.

**5. What is the research contribution?**
- A side-by-side, leakage-aware evaluation of seven datasets.
- Quantified effects of evaluation design: voraus-AD 0.975 → 0.300; cross-robot drops of 0.147-0.399; ME-AD failure on unseen operations.
- Documented data-quality problems, such as 964 duplicated AURSAD recordings.
- A reproducible, checksum-verified prediction architecture.

**6. Is there any algorithmic novelty?**
No. All models are standard. The contribution is in system design, evaluation methodology and findings.

### Algorithms

**7. Why Random Forest?**
It handles nonlinear interactions and mixed feature scales, is robust with moderate data, and gives impurity importance [20]. It was selected for UCI LP5, UR3 grip loss, voraus-AD and KUKA by validation or inner-CV macro F1.

**8. Why Gradient Boosting?**
Boosting fits trees sequentially to the remaining errors and often performs well on tabular data. Gradient Boosting was selected for UCI LP2 and LP3 and UR3 protective stop; Histogram Gradient Boosting for Handover.

**9. Why SVM?**
An RBF SVM can model nonlinear boundaries in standardised feature space. It was a candidate in every Phase 8A search but was not selected for any served task. One-Class SVM was used as a comparison anomaly detector.

**10. Why Extra Trees?**
Extra Trees randomise split thresholds, which reduces variance [21]. They were selected for UCI LP1 and LP4.

**11. Why Logistic Regression for AURSAD?**
It had the best validation macro F1 (0.519) among the candidates. A linear model with balanced class weights worked as well as the more complex ones on 105 summary features.

**12. How were hyperparameters chosen?**
Small fixed grids, compared on validation data (Phase 8A, Handover) or in inner CV folds (UCI). Test data were never used.

**13. Is one algorithm better overall?**
No. Selection varied across folds (6-13 configurations per UCI task), and datasets are not comparable. Evaluation design mattered more than algorithm choice.

### Anomaly detection

**14. What is anomaly detection?**
Learning what normal behaviour looks like and flagging observations that deviate from it, without needing labelled failure categories [19].

**15. How does Isolation Forest work?**
It builds random trees that split features at random values. Anomalies are "few and different", so they are isolated in fewer splits. A short average path length means a high anomaly score [17].

**16. How was the anomaly threshold set?**
At the 95th percentile of anomaly scores on normal validation data. For UCI it was set on out-of-fold normal training scores. This fixes the expected false-positive rate on normal data at about 5%, before any test data are seen.

**17. Why was Isolation Forest kept when other detectors scored higher ROC-AUC on some tasks?**
It was chosen in advance. Switching after seeing test results would be selection on test data, which biases the estimate.

**18. Why does AURSAD have ROC-AUC 0.660 but recall 0.049?**
ROC-AUC measures ranking over all thresholds. At the fixed threshold almost all faults score below it. A usable detector needs a good operating point, not just a good ranking.

**19. What does a ROC-AUC below 0.5 mean on ME-AD tasks 2 and 6?**
Faulty test cycles scored as more normal than healthy test cycles. The unseen operations differ from training operations more than the fault changes the signals, which is domain shift.

**20. Is ME-AD task 1 (ROC-AUC 1.000) evidence of joint 3 fault detection?**
No. Joints 4 and 6 separate the cycles just as well, and healthy cycles always come before faulty ones, so time drift is confounded with the fault.

### Leakage and validation

**21. What is data leakage?**
Information that would not be available at prediction time reaching the training or selection process. Examples are duplicated records across splits, the same session in train and test, or tuning on test data [24]. It inflates reported performance.

**22. Give an example of leakage you found.**
- UCI: exact-hash grouping let linked records (shared or time-shifted rows) appear on both sides of 423 of 500 splits.
- AURSAD: 964 recordings are exact duplicates, 60 pairs with conflicting labels.
- voraus-AD: repeating recording settings across train and test.

**23. What is cross-validation?**
Splitting data into k folds, training on k-1 and testing on the remaining fold, rotating through all folds, and averaging the results.

**24. What is nested cross-validation and why did you use it for UCI?**
An inner CV loop chooses the model inside each outer training fold, and the outer fold scores it. Tuning and evaluating on the same folds is optimistic; nested CV is nearly unbiased [25, 26]. UCI is too small for a fixed test split.

**25. What is group-aware splitting?**
Keeping all related observations (same session, cycle, recording block or overlap group) in one partition, so near-copies never appear on both sides.

**26. Why did you report validation scores separately?**
Validation data chose the model, so its score is optimistic (for example Handover validation 0.575 vs test 0.487). Only test or nested-CV scores are quoted as performance.

**27. Could the KUKA result (0.989) be leaked?**
Possibly. The public windows have no session identifiers, so blocks of 50 consecutive windows were used. Session leakage cannot be ruled out, and the score is labelled probably optimistic.

**28. Was test data ever used for tuning?**
No. Phase 8A selected on validation data and scored test data once. Handover froze the model before extracting test features. 16 of 16 Phase 8A scores were reproduced from the saved models.

### Metrics

**29. What is macro F1?**
The unweighted mean of per-class F1 scores, where F1 = 2PR/(P+R). Every class counts equally, regardless of size.

**30. Why macro F1 instead of accuracy?**
Several tasks are imbalanced. UR3 grip loss has accuracy 0.968 but macro F1 0.597, because predicting "no grip loss" is almost always right.

**31. What is balanced accuracy?**
The mean recall across classes.

**32. How were confidence intervals computed?**
95% percentile bootstrap, resampling whole groups (cycles, settings, blocks or trials) so that correlated observations stay together.

**33. What is the majority baseline and why include it?**
The score of always predicting the most frequent training class. It shows whether a model learned anything beyond class frequency.

### Results

**34. What are your best results?**
- KUKA contact classification 0.989 (probably optimistic).
- UCI LP1 0.968.
- UCI LP4 0.948.

**35. What are your weakest results?**
- voraus-AD unseen settings 0.300.
- UCI LP2 0.486.
- Handover 0.487.
- AURSAD 0.494.

**36. What is your Handover result?**
Macro F1 0.487 (95% CI 0.402-0.565) and accuracy 0.500 on 148 usable test trials. That is above all baselines but moderate. It was weaker on Kinova (0.350) and on robot-to-human handovers (0.312).

**37. Why did voraus-AD performance drop?**
- **The drop:** with shared recording settings, macro F1 is 0.975; with whole settings held out per class, it is 0.300.
- **Interpretation:** models learn setting-specific signatures that do not carry over.
- **Supporting evidence:** the top signal, supply voltage, may carry session information rather than fault physics.

**38. Why is cross-robot generalisation difficult?**
- Robots differ in kinematics, motions and sensors. In Handover, HSR uses a wrist F/T sensor while Kinova wrench is simulated from joint torques.
- Feature distributions shift, so a decision boundary learned on one robot does not fit the other.
- Transfers dropped macro F1 by 0.147-0.399.

**39. Did target normalisation fix the cross-robot problem?**
Only partly from Kinova to HSR (-0.241 → -0.147). It did not help from HSR to Kinova (-0.399).

**40. Which sensor signals mattered most?**
- AURSAD: TCP force (0.287 drop).
- Handover: torque magnitude (0.194).
- voraus-AD: supply voltage (0.186).
- KUKA: joints 4 and 7.

These show model dependence, not causation.

**41. Why is feature importance not causation?**
It measures how much the model's score changes when a feature is scrambled. Correlated features share importance, and a model can rely on a proxy, such as a session-related voltage.

**42. Why are UCI LP1 importances so small?**
Many correlated features carry the same information, so permuting one barely hurts the model.

### Severity and scope

**43. Why is severity estimation experimental?**
- **Inputs:** uncalibrated counts.
- **Constants:** 60, 50000 and 15 have no documented derivation.
- **Labels:** there are no severity labels.
- **Ordering:** on LP3, the index ranks classes (Spearman 0.854), but class means are not monotonic (moved 7.72 > lost 7.47).
- **Status:** it is an experimental abnormality magnitude, not damage.

**44. Why is severity only for UCI?**
The formula is defined on 15x6 force/torque windows. Other datasets have different sensors and no severity labels, so applying it there would be meaningless.

**45. Why is this not failure prediction?**
- **Labels:** they describe completed executions or concurrent states.
- **Data:** there are no pre-failure windows with future labels.
- **What the models do:** they diagnose or detect what has already happened in a recording.
- **What forecasting would need:** run-to-failure data.

**46. Can the system estimate remaining useful life?**
No. ME-AD shows progressive degradation, but it has no RUL ground truth. The weak upward trend of the task-1 anomaly score (Spearman 0.341) is descriptive only.

**47. Why is there no overall health percentage on the dashboard?**
No such score was defined or validated. Combining unrelated model outputs into one number would be invented.

**48. Is the confidence value a probability of being correct?**
No. It is an uncalibrated classifier probability; no calibration was done.

### Architecture and dashboard

**49. How does the unified prediction interface work?**
1. The registry maps each dataset-task to one model file, its SHA-256, its feature list and its interface.
2. The interface verifies the checksum.
3. It validates the input schema and feature order.
4. It runs that one pipeline and returns the prediction with an explanation.

**50. What happens if a model file is changed or missing?**
The checksum check fails and the result is MODEL UNAVAILABLE. No other model is substituted.

**51. How do you stop a user uploading the wrong dataset's data?**
- **Feature rows:** must name every registered feature, and headerless files are rejected.
- **Other checks:** dimensions, platform and missing values are validated.
- **Cross-dataset uploads:** features from one dataset are rejected by another dataset's schema. A test covers this.

**52. Can uploaded files execute code?**
No. Files are decoded as UTF-8 CSV text and parsed numerically. Binary content, non-numeric cells and oversized files are rejected.

**53. How did you test the system?**
- 577 automated tests: the 481 earlier tests plus 96 dashboard tests.
- Covered areas: registry, routing, validation, every model, predictions, exports and error handling.
- A live headless-browser run of all 12 pages.

**54. Why do demonstration samples come only from training or validation data?**
So that the dashboard never exposes or reuses test data. Predictions on training records only illustrate the output; they are not evidence of accuracy.

### Literature and positioning

**55. How does your KUKA result compare with the original paper?**
Zhang et al. report 99.6% accuracy within 20 ms [7]. My 0.989 macro F1 is consistent with that, but the protocols differ, so the numbers are not directly comparable.

**56. How does your Handover work differ from the dataset paper?**
The paper's baselines use video [3]. I used wrench signals only, so my results show what force/torque alone can do. They are not a comparison with the video baselines.

**57. What does the literature say about leakage?**
It is common and can reverse conclusions. Kapoor and Narayanan found leakage in 294 papers across 17 fields [27]; Kaufman et al. formalised it [24].

**58. How did you verify your references?**
Each was checked against a publisher, DOI, IEEE Xplore, arXiv, ACM, JMLR or repository record. References I could not verify were omitted.

### Limitations and future

**59. What are the main limitations?**
- Small or single-set-up datasets.
- Incompatible sensors and labels.
- Uncalibrated units.
- A confounded cross-robot test.
- Session leakage risk where IDs are missing.
- Uncalibrated confidence.
- Summary-statistic features.
- No pre-failure data, RUL or live hardware.

**60. What would you do next?**
- Domain adaptation for cross-robot transfer.
- Temporal deep models.
- Online detection.
- Confidence calibration.
- Record one failure taxonomy on two robots.
- Run-to-failure data for real prognosis.
- Read-only live monitoring on a lab robot.
