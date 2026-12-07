# Final Viva Guide

Project: **Comparative Machine Learning-Based Robot Failure Diagnosis Across Heterogeneous Robotic Datasets: A Leakage-Aware Evaluation**

This guide builds on `reports/phase9_viva_questions.md`. It has 88 questions in 15 categories. Every number comes from `reports/phase9_consolidated_results.csv`, and the key numbers were re-checked against the source files in `reports/phase10_final_results_verification.md` (21/21 match). The 25 questions marked ★ are the ones the brief listed as most important.

**Three rules for every answer:**
1. Say "diagnosis of recorded data", never "prediction of future failures".
2. Quote the honest number (voraus-AD 0.300, not 0.975).
3. When you do not know, say so. Do not guess.

---

## 1. Basic project questions

**Q1 ★ What is robot failure diagnosis?**
Identifying what went wrong in a robot execution from its sensor data, after the event. *Simple terms:* the robot's sensors are like a flight recorder; diagnosis reads the recording and names the problem. *Example:* a UCI LP1 force/torque window is classified as "collision" or "obstruction".

**Q2 ★ What is the difference between failure diagnosis and failure prediction?**
Diagnosis recognises a failure that has already happened (or is happening) in a recording. Prediction (prognosis) forecasts that a failure will happen later, often as remaining useful life (RUL). *Example:* telling a doctor "this X-ray shows a fracture" is diagnosis; "this bone will break in six months" is prognosis. This project does diagnosis only.

**Q3 What does your system actually do?**
It takes a recorded window, trial or recording from one of seven datasets, checks the input, and runs the frozen model registered for that dataset and task. It returns a failure category (classification) or a normal/abnormal decision (anomaly detection), plus explanations. All of this runs offline in a Streamlit dashboard.

**Q4 Why is the title different from the original "Failure Prognosis" title?**
None of the datasets supports prognosis. UCI windows are recorded after a failure is detected, Handover/voraus-AD/KUKA/AURSAD contain completed episodes, UR3 labels are concurrent flags, and ME-AD has degradation but no RUL ground truth. Claiming prognosis would be false, so the title says diagnosis.

**Q5 Is this a real-time robot monitoring system?**
No. It analyses recorded files and is not connected to a robot. The dashboard states this on every prediction page.

**Q6 What are the main outputs of the project?**
(1) A leakage-aware comparison of 17 tasks on 7 datasets, (2) data-quality findings, (3) frozen, checksum-verified models, (4) a multi-dataset prediction interface, (5) a 12-page dashboard, and (6) 577 automated tests.

## 2. Research motivation

**Q7 ★ Why did you select this research problem?**
Robot failures cost time and can be unsafe, and public datasets for robot failures now exist. Each dataset is usually studied alone, under its own protocol. I wanted to know how standard ML performs across very different robot data when evaluated strictly, because leakage is a known cause of inflated results in ML research.

**Q8 Why not propose a new algorithm?**
With small public datasets, a new algorithm would be hard to validate fairly. The literature (Cawley & Talbot; Kapoor & Narayanan) shows that evaluation errors can be larger than differences between algorithms. A careful evaluation is a more honest and useful B.Tech contribution.

**Q9 Who would use this work?**
Researchers comparing robot datasets, and engineers who want to know how much to trust a reported accuracy. The dashboard is a teaching and audit tool for recorded data, not a factory product.

**Q10 What is the main finding in one sentence?**
The evaluation design changed the conclusions more than the choice of algorithm. For example, voraus-AD went from 0.975 to 0.300 macro F1 just by holding out recording settings.

## 3. Dataset-related questions

**Q11 ★ Why did you use multiple datasets?**
One dataset shows performance on one robot, one sensor and one protocol. Seven datasets let me see how results vary with robot, sensor, failure type and evaluation design. They also let me test generalisation, which a single dataset cannot do.

**Q12 Name the seven datasets and robots.**
UCI Robot Execution Failures (robot not named), Handover Failure Detection (Toyota HSR, Kinova Gen3), UR3 CobotOps (UR3), voraus-AD (Yu-Cobot), KUKA LWR4+ collisions (KUKA LWR4+), AURSAD (UR3e with OnRobot screwdriver), ME-AD (Mitsubishi RV-7FM-D1-S15).

**Q13 What sensors do they use?**
Wrist force/torque (UCI, Handover, AURSAD), joint torques (KUKA, ME-AD), joint currents and speeds (UR3, AURSAD), and 130 controller signals (voraus-AD).

**Q14 How many tasks did you build?**
17 registered tasks: 11 classification and 6 anomaly detection, plus 4 anomaly detectors stored inside the UCI LP1, LP2, LP4 and LP5 bundles.

**Q15 What data-quality problems did you find?**
AURSAD: 964 recordings in exact duplicate pairs, 60 pairs with conflicting labels. UCI: LP2 and LP3 share sensor data; every LP4 sequence appears in LP5; two LP5 records conflict. Handover: 14 flat recordings, all on Toyota HSR. ME-AD: 36 CSV columns against 24 documented.

**Q16 Why do duplicates matter?**
If the same recording is in both training and test, the model is tested on something it has already seen, so the score is inflated. AURSAD went from 2,042 to 1,500 recordings after deduplication. The preliminary 0.538 macro F1 (before deduplication) is not used; the reported value is 0.494.

**Q17 Why did you not combine all datasets into one model?**
They have different robots, sensors, units, sampling rates and failure labels, with no shared failure category. Combining them would mix incompatible features. Each dataset has its own pipeline and model.

**Q18 Are the datasets licensed for this use?**
Yes, all are public. The licences are recorded in the registry: the UCI repository terms for UCI; CC BY 4.0 for Handover, UR3, KUKA and AURSAD; CC BY-NC-SA 4.0 for voraus-AD; CC BY-SA 4.0 for ME-AD.

## 4. Data preprocessing

**Q19 What preprocessing did you do?**
Dataset-specific readers, resampling (Handover to 100 Hz), windowing, removal of flat or invalid recordings, deduplication (AURSAD), exclusion of target-derived and time-dependent columns, and imputation and scaling fitted on training rows only.

**Q20 Why fit the scaler only on training data?**
The scaler learns a mean and standard deviation. If it learns them from test data, test information leaks into the model. *Example:* it is like letting a student see the exam's average mark before the exam.

**Q21 How did you handle missing values?**
With a median imputer inside the model pipeline, fitted on training data. The prediction interface rejects inputs with missing required features instead of guessing.

**Q22 Why were 3 Handover test trials excluded?**
They were flat (constant) recordings with no usable signal. 151 test trials are labelled; 148 are usable.

## 5. Feature extraction

**Q23 What is a feature?**
A number that summarises part of the signal, such as the mean or maximum force in a window. Models learn from features instead of thousands of raw samples.

**Q24 Which features did you use?**
Per-signal statistics (mean, standard deviation, minimum, maximum, RMS and related statistics) and physics features such as the resultant force |F| = √(Fx²+Fy²+Fz²) and torque |T|. Feature counts range from 39 (UR3) to 650 (voraus-AD).

**Q25 What are the UCI feature representations?**
raw_90 (15×6 values), statistical_90, physics_13 and combined_122. Validation chose combined_122 for LP1, LP2, LP3 and LP5, and statistical_90 for LP4.

**Q26 What is RMS?**
Root mean square: √(average of squared values). It measures the overall signal energy whatever the sign. *Example:* a vibrating force that averages to zero still has a large RMS.

**Q27 Why not use deep learning on raw signals?**
The datasets are small (UCI LP2 has 47 records), and deep models need more data and are harder to validate and explain. Temporal deep models are listed as future work.

## 6. Machine learning algorithms

**Q28 ★ What is Random Forest?**
Many decision trees, each trained on a random sample of rows and features; the forest votes. *Simple terms:* asking many slightly different experts and taking the majority. Served for UCI LP5, UR3 grip lost, voraus-AD (unseen settings) and KUKA.

**Q29 ★ What is Extra Trees?**
Extremely Randomised Trees: like Random Forest, but split thresholds are also chosen at random, which adds variety and often reduces overfitting. Served for UCI LP1 and LP4.

**Q30 ★ Why did you use Gradient Boosting?**
I did not pick it in advance. Several model families were trained, and Gradient Boosting had the best validation macro F1 for UCI LP2, LP3 and UR3 protective stop. Histogram Gradient Boosting was selected for Handover in Phase 7. Boosting builds trees one after another, each correcting the previous trees' errors, so it is good at subtle patterns.

**Q31 What is Histogram Gradient Boosting?**
A fast version of gradient boosting that first groups each feature's values into bins (a histogram). It handles larger data efficiently. It is used for the Handover outcome model with per-robot scaling.

**Q32 Why Logistic Regression for AURSAD?**
It had the best validation macro F1 among the candidates. It is a simple linear model, which is a reminder that the most complex model is not always the best.

**Q33 Which candidates did you try?**
Logistic Regression, RBF-SVM, Random Forest, Extra Trees, Histogram Gradient Boosting and k-nearest neighbours in Phase 8A, plus Gradient Boosting variants in the UCI and Handover phases. Selection used validation data only.

**Q34 How were hyperparameters chosen?**
With a small grid per family, scored by validation macro F1 (Phase 8A) or by inner cross-validation (UCI nested CV). The test set was never used for selection.

## 7. Classification

**Q35 What is classification here?**
Assigning each recording to one of the known failure labels. *Example:* KUKA windows are labelled free motion, intentional contact or accidental collision.

**Q36 ★ What is Macro F1?**
F1 is the harmonic mean of precision and recall for one class. Macro F1 averages F1 over all classes equally. *Simple terms:* every class gets one vote, so a rare failure class counts as much as the common normal class.

**Q37 ★ Why is accuracy not sufficient?**
With imbalanced data, a model can get high accuracy by mostly predicting the majority class. *Example:* UR3 grip lost has accuracy 0.968 but macro F1 only 0.597, because the rare grip-loss class is often missed.

**Q38 What are precision and recall?**
Precision: of the recordings the model called "failure", how many really were failures. Recall: of the real failures, how many the model found.

**Q39 What is a baseline and why report it?**
A trivial model, for example always predicting the most common class. It shows the minimum score. Every served classifier beats its majority baseline. For example, Handover scores 0.487 against a baseline of 0.102.

**Q40 What are your best and worst classification results?**
Best: KUKA contact 0.989 (CI 0.984–0.993). Worst served: voraus-AD unseen settings 0.300 (CI 0.119–0.337). Full range: 0.300 to 0.989.

**Q41 What does the confidence value in the dashboard mean?**
It is the classifier's highest class probability. It is not calibrated, so 0.9 does not mean a 90% chance of being correct. The dashboard labels it "uncalibrated".

## 8. Anomaly detection

**Q42 ★ What is the difference between classification and anomaly detection?**
Classification learns from labelled examples of each failure type and names the type. Anomaly detection learns only what normal looks like and flags anything different, without needing failure labels. *Example:* a security guard who knows every employee's face (normal) flags any stranger, without knowing who the stranger is.

**Q43 ★ What is Isolation Forest?**
An unsupervised method that isolates points with random splits. Unusual points are isolated in fewer splits, so they get a higher anomaly score. The project uses 300 trees, trained on normal training data only.

**Q44 How is the anomaly threshold chosen?**
At the 95th percentile of scores on normal validation data, fixed before testing. This aims at about 5% false alarms on normal data, and it is not tuned on test labels.

**Q45 How well do the detectors perform?**
UCI: ROC-AUC 0.984–1.000, FPR 0.038–0.080 (out-of-fold). ME-AD task 1: ROC-AUC 1.000. Mixed on ME-AD task 7 (0.822), task 3 (0.719) and voraus-AD (0.720). Weak on AURSAD (0.660) and UR3 abnormal state (0.583).

**Q46 What is ROC-AUC?**
The probability that a randomly chosen anomaly gets a higher score than a randomly chosen normal sample. 1.0 is perfect, 0.5 is random guessing, and below 0.5 is worse than random.

**Q47 Why did ME-AD tasks 2, 4, 5 and 6 fail?**
They test operations the detector never saw. ROC-AUC was 0.067, 0.612, 0.433 and 0.162. A new operation looks "different" whether it is healthy or faulty, so the detector cannot separate them. These detectors are not served.

**Q48 Why use One-Class SVM and Mahalanobis if they are not served?**
As comparisons, to check that the conclusions do not depend on one detector. Isolation Forest was the pre-chosen, saved detector; the comparison results are reported honestly even where another method scored higher.

## 9. Leakage and evaluation

**Q49 ★ Why is data leakage dangerous?**
It lets information from the test set reach training, so the model is tested on something it has partly seen. The score then looks better than real-world performance. *Example:* a student who has seen the exam paper scores 100%, but has not learnt the subject.

**Q50 ★ What is a leakage-aware evaluation?**
An evaluation designed so that nothing about the test data influences training or model selection: split by group, trial, setting or time before fitting anything; fit preprocessing on training data only; choose models on validation data; test once.

**Q51 ★ What is cross-validation?**
Splitting data into k parts (folds), training on k−1 and testing on the remaining one, and rotating so each part is tested once. It gives a more stable estimate on small datasets.

**Q52 What is nested cross-validation and why did you use it for UCI?**
An outer loop measures performance, and an inner loop chooses the model inside each outer training set. This stops model selection from using the outer test fold. For UCI: 5 repeats × 5 outer folds, with inner 3-fold selection and overlap groups.

**Q53 What are "groups" in group-aware splitting?**
Records that must stay together, for example overlapping UCI records or recordings from the same session. If one copy is in training and another in test, the result leaks.

**Q54 How was Handover split?**
Official partitions: about 327 training, 100 validation and 148 usable test trials. The model was frozen before test features were extracted.

**Q55 How was voraus-AD split for diagnosis?**
Whole recording settings were held out, so test settings were never seen in training. A second split that repeats settings gives 0.975; it is reported only as an optimistic check and is not served.

**Q56 What are confidence intervals in your tables?**
95% intervals from bootstrap resampling of test groups (500 resamples). They show how much the score could vary by chance. *Example:* Handover 0.487 has CI 0.402–0.565.

## 10. Cross-robot generalisation

**Q57 ★ What is cross-robot generalisation?**
Training a model on data from one robot and testing it on a different robot, to see whether the knowledge transfers.

**Q58 What did you find?**
On Handover, HSR→Kinova changed macro F1 by −0.395 (no adaptation) and −0.399 (target-normalised) compared with training on Kinova itself (0.529). Kinova→HSR changed it by −0.241 and −0.147 compared with within-HSR (0.518). All four 95% CIs are below zero, so generalisation was **not** demonstrated.

**Q59 ★ Why did the model perform differently across robots?**
The robots differ in their arms, grippers and motion, and in how the wrench was measured: the HSR has a wrist force/torque sensor, while the Kinova wrench is simulated from joint torques (Phase 7 report). The same failure therefore produces different signals, and target normalisation only partly helps.

**Q60 Did you test transfer between the other datasets?**
Not as failure transfer, because no two datasets share both a robot and a failure category, so it is marked NOT SUPPORTED. I measured sensor-domain shift: normal UR3 and UR3e joint currents can be told apart with ROC-AUC 0.998, so the domains differ strongly.

**Q61 Why is the direction important?**
The losses differ by direction (about −0.40 one way, −0.15 to −0.24 the other), so one "cross-robot score" would hide this. Always quote both directions.

## 11. Explainable AI

**Q62 ★ What is explainable AI?**
Methods that show why a model gave its output, for example which sensor signals it relied on. It helps engineers check whether a model is sensible.

**Q63 ★ What is feature importance?**
A measure of how much the model depends on each feature. Permutation importance shuffles one feature (or a whole signal) and measures the drop in macro F1. A bigger drop means more importance.

**Q64 Which signals were most important?**
AURSAD: TCP force (drop 0.287). Handover: torque magnitude (0.194). voraus-AD: supply voltage (0.186). UR3 grip lost: Current J1 (0.154). UR3 protective stop: Current J2 (0.131). KUKA: joints 4 and 7 (about 0.13). UCI LP2/LP3: lateral force mean.

**Q65 Does importance prove the physical cause of a failure?**
No. It shows model dependence or association. *Example:* supply voltage being important in voraus-AD may reflect recording conditions, not the failure mechanism.

**Q66 What is SHAP and did you use it?**
SHAP (Shapley additive explanations) splits a prediction among features fairly, using game theory. TreeSHAP was computed for tree models where available. Where it was not computed (for example the Handover HGB model), the dashboard says NOT EVALUATED.

**Q67 How are single predictions explained in the dashboard?**
By occlusion: each feature is replaced by its normal-training median, and the change in predicted-class probability is shown.

## 12. Dashboard implementation

**Q68 What technology did you use?**
Python, Streamlit (multipage), Plotly charts, pandas, NumPy, scikit-learn 1.9.1, joblib and reportlab for PDFs. It runs locally at localhost:8501.

**Q69 What are the 12 pages?**
System Overview, Dataset & Robot Selection, Failure Classification, Health Monitoring, Anomaly Detection, Severity Assessment, Explainable AI, Model Performance, Cross-Robot Analysis, Dataset Explorer, Sensor Visualisation and Prediction History.

**Q70 How does the dashboard prevent misuse?**
It offers only registered datasets and one registered model per task (no fallback), checks the model's SHA-256 before loading, validates file type, size, columns, row counts and numbers, and rejects bad input with UNSUPPORTED INPUT and a reason. Test-set records are never offered as demo inputs.

**Q71 What happens if I upload a wrong file?**
It is rejected. *Example from Phase 10 testing:* a 14-row UCI file gives "Expected 15 rows x 6 channels or 1 row of 90 values; received 14 x 6."

**Q72 What do the status labels mean?**
NORMAL and ABNORMAL are model decisions. WARNING means the classifier and detector disagree or another caution applies. UNSUPPORTED INPUT means the input was rejected. MODEL UNAVAILABLE means the model file is missing or failed its check. NOT EVALUATED means no validated method exists for that output.

**Q73 How was the dashboard tested?**
96 AppTest tests within the 577-test suite, plus a Phase 10 live Chrome run of 33 checks across all 12 pages and workflows A–E (all PASS, in Linux). The Windows 11 run is pending on my own machine.

## 13. Experimental results

**Q74 Summarise the UCI results.**
Nested CV macro F1: LP1 0.968, LP2 0.486, LP3 0.667, LP4 0.948, LP5 0.733. LP1 and LP4 are strong, and LP2 is weak (47 records, many similar classes).

**Q75 Summarise the Handover result.**
Held-out test: macro F1 0.487 (CI 0.402–0.565), accuracy 0.500, on 148 trials, against a majority baseline of 0.102. Better on human-to-robot (0.619) than robot-to-human (0.312) handovers, and better on HSR (0.546) than Kinova (0.350).

**Q76 Summarise the Phase 8A classification results.**
UR3 grip lost 0.597, protective stop 0.756, voraus-AD unseen settings 0.300, KUKA 0.989, AURSAD 0.494.

**Q77 Why is KUKA so high?**
Collisions create strong, clear torque signatures, and there are 28,641 windows. However, the dataset has no session identifiers, so I could split only by file order, and 0.989 may be optimistic.

**Q78 ★ What is the Experimental Abnormality Severity Index?**
A dimensionless score for UCI windows: ASI = 0.4·max|F|/60 + 0.3·Σ|F|²/50000 + 0.3·max|T|/15. It summarises how strong the force/torque disturbance is, and is read only relative to the task's normal records.

**Q79 ★ Why is the severity index not physical damage?**
UCI values are uncalibrated sensor counts, the weights were chosen by design rather than learnt from damage data, and no damage measurements exist to validate it. On LP3, the means did not increase in the expected order (moved 7.72, lost 7.47), and the bootstrap probability of increasing means was only 0.427. It is labelled experimental and is UCI-only.

## 14. Research gap and contributions

**Q80 ★ What is the research gap?**
In the reviewed sources, these robot datasets are evaluated individually, and leakage-aware partitions, fixed-threshold detector operating points and explicit shift tests are not reported together. I claim this only for the literature I reviewed.

**Q81 ★ What is the actual novelty of the project?**
Not a new algorithm. The novelty is the combination: one leakage-aware evaluation across seven heterogeneous robot datasets; measured effects of evaluation design (0.975→0.300; cross-robot losses; unseen-operation failure); documented data-quality issues (964 AURSAD duplicates); and a reproducible, checksum-verified interface and dashboard.

**Q82 How did you make sure your references are real?**
All 29 references were checked against publisher, DOI, repository or proceedings records. Unverifiable details were removed in Phase 9.

## 15. Limitations and future work

**Q83 ★ What are the limitations?**
No prognosis or RUL; offline only; no demonstrated cross-robot generalisation; an experimental, UCI-only severity index; modest scores on hard tasks (Handover 0.487, voraus-AD 0.300, AURSAD 0.494); small datasets; uncalibrated confidence; no KUKA session IDs; the dashboard not yet run on Windows 11 in Phase 10.

**Q84 ★ Why does the system not predict future failures?**
Because no dataset contains run-to-failure histories with failure times. Without them a forecast cannot be trained or validated. Claiming it would be scientifically wrong.

**Q85 ★ How can this project be extended?**
Domain adaptation and transfer learning for cross-robot use; temporal deep models and online detection; calibrated confidence; calibrated sensors for a meaningful severity scale; run-to-failure data for forecasting and RUL; live robot integration after validation; one failure taxonomy recorded on several robots.

**Q86 If you had more time, what would you do first?**
Collect or find a dataset with the same failure types recorded on two robots, and test domain adaptation on it. This targets the clearest negative result.

**Q87 Would you deploy this in a factory?**
Not as it stands. It is reliable only for recordings similar to its training data, and it is not validated on new robots, settings or operations, or connected live.

**Q88 What did you learn personally?**
That a high score is not automatically a good result. How the data are split and checked can matter more than the model, and honest reporting of negative results is part of good engineering.
