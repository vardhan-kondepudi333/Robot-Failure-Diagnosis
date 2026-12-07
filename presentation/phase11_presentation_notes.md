# Presentation Notes: what to say on each slide (Phase 11 and 13 edition)

Deck: `presentation/phase11_final_project_presentation.pptx` (24 slides). Target time: 14–16 minutes. If you are limited to 10–12 minutes, skip slides 6, 9 and 11, or present the original 18-slide deck (`presentation/phase10_final_project_presentation.pptx`) and keep slides 16–21 as backup. The same notes are stored as speaker notes inside the PowerPoint file.

Before presenting: on slide 1, replace "Student name · Register number · Project guide · Department" with your real details.

## Slide 1
Good morning. My project is titled "Comparative Machine Learning-Based Robot Failure Diagnosis Across Heterogeneous Robotic Datasets: A Leakage-Aware Evaluation." In simple words, I used machine learning to recognise failures in recorded robot data from seven different public datasets, and I tested the models carefully so the results are honest.

## Slide 2
Robots fail in many ways: they collide, get blocked, drop objects, fail to hand an object to a person, or make screwdriving mistakes. Their sensors, such as force/torque sensors, joint torque sensors and motor currents, record what happened. Machine learning can read these recordings and say which failure happened. This is called diagnosis. Prognosis means predicting a failure before it happens. My project does diagnosis only, because none of the datasets supports predicting the future.

## Slide 3
My problem statement is on the slide. There are three difficulties. First, the datasets are very different: different robots, sensors, units and labels. Second, there is a risk of data leakage, which can make results look better than they are. Third, we do not know whether a model trained on one robot or setting will still work on another one.

## Slide 4
This example shows why careful evaluation matters. On the voraus-AD dataset, a model scored 0.975 macro F1 when the same recording settings appeared in both training and test. When I held out whole settings, so the test settings were truly new, the score fell to 0.300. The second number is the honest one, and it is the one I report and serve. This is the main motivation for my work.

## Slide 5
I set nine objectives. Six were achieved. Algorithm comparison and anomaly detection were partly achieved, and the severity assessment is only experimental. Generalisation across robots was tested, but it was not demonstrated; the results showed the opposite. My original title also mentioned prognosis, but the data does not support it, so I did not claim it.

## Slide 6
I reviewed 29 sources and checked every reference against its DOI or publisher. The table shows five themes. The most important point is the evaluation-validity papers: they show that leakage and repeated model selection can inflate results. The high scores reported in some dataset papers, such as 99.6% for KUKA collisions, were measured under each paper's own protocol.

## Slide 7
The gap: in the sources I reviewed, each robot dataset is evaluated alone, and leakage-aware splits, fixed detector thresholds and shift tests are not reported together. My contribution is one careful comparison across seven datasets, a measured effect of evaluation design, data-quality findings such as 964 duplicate recordings in AURSAD, and a tested interface and dashboard. I do not claim a new algorithm, prognosis, live monitoring or cross-robot generalisation.

## Slide 8
This is the architecture of the system I actually built. Each of the seven datasets goes through inspection, preprocessing, feature extraction and leakage-aware splitting. Models are trained, chosen on validation data, frozen with a SHA-256 checksum and tested once. The prediction interface and the Streamlit dashboard sit on top. The red box lists what the system does not include.

## Slide 9
These are the seven datasets. They cover eight robot platforms, counting UCI's unnamed robot, and very different sensors: wrist force/torque, joint torque, motor current and controller signals. For AURSAD I found 964 recordings in exact duplicate pairs, 60 of them with conflicting labels, and removed them before splitting, leaving 1,500 recordings. Altogether there are 17 tasks: 11 classification and 6 anomaly detection.

## Slide 10
Each dataset has its own reader, because the formats are different. From each window or recording I compute simple statistics such as mean, standard deviation, minimum, maximum and RMS, plus physics features such as the resultant force, which is the length of the force vector. For example, a UCI window has 15 time steps and 6 channels, and becomes 122 features. Scalers are fitted on training rows only, so test data never influences preprocessing.

## Slide 11
I used standard, explainable machine-learning models. For each task, several model families were tried, and the one with the best validation macro F1 was kept: Extra Trees, Gradient Boosting, Random Forest, Histogram Gradient Boosting or Logistic Regression, depending on the task. For anomaly detection I used Isolation Forest, trained only on normal data, with its threshold fixed at the 95th percentile of normal validation scores. One-Class SVM and Mahalanobis distance were used only for comparison.

## Slide 12
Leakage means information from the test set reaching training. I prevented it differently for each dataset: nested group-aware cross-validation for UCI, the official locked test set for Handover, held-out recording settings for voraus-AD, duplicate removal for AURSAD and the official cycle ranges for ME-AD. My main metric is macro F1. It averages the F1 score over all classes, so a rare failure class matters as much as the common normal class. Accuracy alone can be misleading. For example, UR3 grip-lost accuracy is 0.968, but its macro F1 is only 0.597.

## Slide 13
These are the results of the served classifiers. Macro F1 ranges from 0.300 for voraus-AD with unseen settings to 0.989 for KUKA contact classification. The Handover held-out test gives 0.487 on 148 trials, with accuracy 0.500. On the right are the generalisation tests: voraus-AD falls from 0.975 to 0.300, Handover loses between 0.15 and 0.40 when moved to the other robot, and ME-AD detectors fail on unseen operations. Every classifier still beats its majority-class baseline.

## Slide 14
This is the dashboard. It runs locally in a browser and has 14 pages, including two added in Phase 11. You can use a demonstration sample, a stored training or validation record, a CSV upload or manual entry. It shows clear statuses, and invalid files are rejected with a reason instead of being predicted. Reports export as CSV, TXT and PDF. In Phase 10 all 577 automated tests passed and a live browser check passed 33 out of 33 steps in Linux; Phase 11 added 22 more tests. The screenshot uses a training record, so it shows how the output looks; it is not proof of accuracy.

## Slide 15
On the left are the most important signals by permutation importance. This measures how much macro F1 drops when one signal is shuffled; for AURSAD, TCP force is the most important. This shows what the model depends on, not the physical cause. On the right are the anomaly detectors: almost perfect on UCI, mixed on other datasets, and weak on UR3 and AURSAD. On ME-AD operations the detector never saw, they fail, so those detectors are not served.

## Slide 16
After the main project I asked how to fix the biggest negative result: models do not transfer between robots. I kept the frozen model settings and added a few labelled trials from the new robot. Going from HSR to Kinova, 32 labelled Kinova trials (8 per outcome) raise macro F1 from 0.134 to 0.492. A model trained on all 61 Kinova trials scores 0.529, so most of the loss is recovered. CORAL, an unsupervised alignment method, helps only when there are no labels at all: 0.237. So a few dozen labelled trials are worth more than clever alignment, and zero-label transfer is still not solved.

## Slide 17
Two more questions. First, would a modern raw-signal method beat my features? MiniRocket and MultiRocket on the UCI windows did not: they were equal or worse; after correcting for 27 tests, only LP3 with MultiRocket is significantly worse. Second, can the confidence be trusted? Temperature scaling reduced calibration error for five of six models, four of them significantly. Standard conformal prediction sets looked fine overall but contained the rare grip-lost class only 5.5% of the time, so I switched to class-conditional sets, which raise that to 67%. In the dashboard, an uncertain prediction now shows AMBIGUOUS with the possible classes, like this Handover example. Under shift, as in voraus-AD, the sets become large, which honestly signals that the model does not know.

## Slide 18
Finally, I replayed recorded UR3 cycles row by row through the frozen models. This is a replay of recorded data, not live monitoring. On later test cycles, protective stops are caught 72.5% of the time at the second they start, with about 6 false alarms per hour. Grip loss is caught only 25% of the time, and the unsupervised detector is not usable as an alarm. Event-level results revealed weaknesses that row-level scores hid. I also added an anomaly-score percentile, which ranks a score against normal recordings, as a cleaner replacement for the experimental severity index.

## Slide 19
Two shift failures remained: voraus-AD on new recording settings, and ME-AD detectors on new operations. I tested whether a small commissioning sample fixes them. For voraus-AD, adding 5 labelled samples per class from the new settings raises macro F1 from 0.300 to 0.763. For ME-AD, no fault labels are needed at all: I re-standardised the frozen detector with the first few healthy cycles of the new operation. With 2 cycles, task 6 goes from 0.162 to 0.705; with 10 cycles, all four unseen operations score 0.75 to 1.00. Part of this may be drift, because ME-AD faults are the last cycles of a degradation sequence. The practical lesson is to record a few runs on any new setting or operation before monitoring starts.

## Slide 20
Phase 13 asked whether more features or more models would help. I added 81 new features on UCI: frequency bands, second differences, channel correlations and waveform shape. With the classifier fixed, none of the ten comparisons was significant after Holm correction. One honest detail: the fixed gradient-boosting model only predicted the majority class on the two smallest tasks, so I report those two comparisons as uninformative instead of re-tuning after seeing the result. Soft-voting ensembles of the three best validation candidates were also not significantly better than the served models on any of six tasks. These are negative results, and they support the main message: the remaining errors come from shift, not from model capacity.

## Slide 21
I also stress-tested the frozen served models with simulated input faults on the test partition. With moderate Gaussian noise most models keep 84 to 98 percent of their macro F1, but the UR3 protective-stop model loses 24 percent already at a tenth of a standard deviation and approaches the majority-class baseline. Losing one sensor signal usually costs 0.01 macro F1 or less, but losing the TCP force axis 2 on AURSAD costs 0.27 macro F1. The Evidence and Model Cards dashboard page shows all of this with the hypothesis tests and the model cards. This is a simulated test, not a measurement of real sensor faults.

## Slide 22
These are my limitations, and I want to be clear about them. The project does no prognosis and no live monitoring. It does not demonstrate cross-robot transfer without labelled data from the new robot. The severity index is experimental, uses uncalibrated UCI counts and is not physical damage. Some tasks have modest scores, and some datasets are small.

## Slide 23
To conclude: standard machine learning works well on recorded robot failures when the failure signal is strong and the conditions match training. It drops sharply when settings, operations or robots change. My main finding is that the evaluation design changed the conclusions more than the choice of algorithm. Phase 11 added that a few dozen labelled trials on a new robot, a short commissioning sample for new settings or operations, calibrated class-conditional prediction sets and event-level replay helped more than exotic models.

## Slide 24
Future work: zero-label adaptation beyond CORAL on more robot pairs, raw-signal models on the long recordings, calibration data kept separate from model selection, run-to-failure data before any forecasting, live integration only after validation, and one failure taxonomy recorded on several robots. Thank you. I am happy to take questions.
