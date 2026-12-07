# Phase 11: Research Extensions

Date: 2026-12-02 · Code: `phase11/` · Results: `reports/phase11_artifacts/` · Figures: `reports/figures/phase11/fig15–fig19`

## 0. What changed and what did not

- **New:** seven experiments (A–G), two dashboard pages (Recorded Replay, Research Extensions), calibrated confidence and class-conditional prediction sets on every prediction with held-out calibration data, an anomaly-score percentile, report item 14, and 22 new tests (`tests/test_phase11.py`).
- **Unchanged:** every frozen model file (SHA-256 re-checked by a test), every Phase 5–10 result file, the locked Handover test predictions, all thresholds and the experimental severity index. Calibrators and percentile references are separate files in `models/saved/phase11/`; they change only the confidence shown, never the predicted class.
- **Test data:** Experiments A and E score the official test partitions, which the earlier phases had already used once. All Phase 11 choices (methods, sample sizes, seeds, the significance level of 10%) were fixed in the code before scoring, and no choice was made from a test result. These are therefore additional evaluations of the same test trials, reported in full, including negative results.
- **Environment:** run in the cloud copy of the project (Python 3.13, scikit-learn 1.9.1, numpy 2.3.5, aeon 1.6.0), because the Linux workspace on the user's PC could not start (it needs up to 17 GB of free disk space). Results are deterministic with the stored seeds.

---

## A. How many labelled trials from a new robot are needed? (Handover)

**Question.** Phase 7 showed that a model trained on one robot loses 0.15–0.40 macro F1 on the other robot. How much labelled data from the new robot recovers that loss, and does a standard domain-adaptation method (CORAL) help?

**Design** (`phase11/handover_adaptation.py`).
- The source robot contributes all its training trials. The target robot contributes k labelled training trials, k = 0, 4, 8, 16, 32 (1, 2, 4, 8 per outcome class) or all of them. Each k > 0 is sampled 10 times with stratification.
- Classifier settings are fixed to the frozen Phase 7 source model for that direction (HSR source: Hist Gradient Boosting, lr 0.1, depth 2; Kinova source: Random Forest, min leaf 3). Nothing was re-tuned.
- Four methods:
  - target only;
  - source + target with shared scaling ("pooled");
  - source + target, each robot scaled by its own unlabelled training statistics;
  - CORAL (source feature covariance re-coloured to the target covariance) + target.
- Scored on the target robot's official test trials: 54 Kinova, 94 HSR. 95% CIs come from a bootstrap over test trials of the seed-averaged macro F1.

**Results** (test macro F1, `expA_handover_adaptation_summary.csv`, Figure 15):

| Direction | Method | k = 0 | k = 8 | k = 16 | k = 32 | all target trials |
|---|---|---|---|---|---|---|
| HSR → Kinova | pooled (shared scaling) | 0.134 | 0.332 | 0.416 | **0.492** (0.384–0.580) | **0.572** (0.421–0.695) |
| HSR → Kinova | per-robot scaling | 0.131 | 0.282 | 0.355 | 0.362 | 0.443 |
| HSR → Kinova | CORAL | **0.237** | 0.286 | 0.313 | 0.346 | 0.354 |
| HSR → Kinova | target only (61 trials) | – | – | – | – | 0.403 |
| Kinova → HSR | pooled | 0.277 | 0.352 | 0.372 | 0.415 | 0.492 |
| Kinova → HSR | per-robot scaling | **0.371** | **0.457** | 0.432 | 0.436 | 0.489 |
| Kinova → HSR | CORAL | 0.297 | 0.398 | 0.409 | 0.428 | 0.492 |
| Kinova → HSR | target only (266 trials) | – | – | – | – | 0.492 |

Reference (Phase 7, unchanged): within-Kinova 0.529, within-HSR 0.518; no-adaptation transfer 0.134 (HSR → Kinova) and 0.277 (Kinova → HSR).

**Findings.**
1. **About 32 labelled trials (8 per outcome) recover most of the loss when moving to Kinova.** Pooled macro F1 rises from 0.134 to 0.492, against 0.529 for a model trained on all 61 Kinova trials. The gain is significant after Holm correction (+0.358, p_Holm = 0.011), and the remaining gap to the within-Kinova model is not significant (−0.037, p_Holm = 1).
2. **With all Kinova trials, adding the HSR data scores 0.572 against 0.529 for Kinova only.** This is a gain in the point estimate, but the confidence intervals overlap widely (0.421–0.695), so **no significant improvement is claimed.**
3. **CORAL helps only when there are no target labels** (0.134 → 0.237 for HSR → Kinova; p = 0.020, not significant after Holm correction). Once labelled target trials are added, it is worse than simple pooling. It needs no target labels, so it is the only option at k = 0.
4. **Kinova → HSR:** per-robot scaling with only 8 labelled HSR trials reaches 0.457 (CI 0.382–0.526), close to within-HSR 0.518. Its gain over zero labels (+0.087, p = 0.033) does not survive Holm correction. Beyond about 16 trials, the methods converge.
5. **Caveat on "target only" for HSR → Kinova:** with the fixed HSR setting (gradient boosting with leaves of at least 20 samples), 4–32 trials are too few for any split, so the model predicts one class (0.097). This is a property of the fixed setting, not of the data.
6. **Generalisation without target labels is still not demonstrated.** The best zero-label result (0.237 HSR → Kinova; 0.371 Kinova → HSR) remains well below the within-robot models.

---

## B. Raw time-series models vs hand-made features (UCI)

**Question.** Would a modern raw-signal method beat the hand-made features?

**Design** (`phase11/uci_minirocket.py`). MiniRocket and MultiRocket (random convolutional kernels, from the aeon library) followed by a ridge classifier, on the raw 15 × 6 force/torque windows. They use exactly the Phase 5 outer protocol: 5 repeats × 5 group-aware folds, overlap groups and seed 42 + repeat. The ridge penalty is chosen inside each outer training set only. Each model is compared with the Phase 5 nested-CV predictions on the same records, using a paired bootstrap over independent record groups.

**Results** (pooled macro F1, `expB_uci_rocket_summary.csv`, Figure 16):

| Task | Phase 5 features | MiniRocket | difference (95% CI) | MultiRocket | difference (95% CI) |
|---|---|---|---|---|---|
| LP1 | 0.968 | 0.918 | −0.050 (−0.104, −0.010) | 0.939 | −0.030 (−0.078, 0.011) |
| LP2 | 0.486 | 0.539 | +0.053 (−0.055, 0.151) | 0.488 | +0.002 (−0.105, 0.112) |
| LP3 | 0.667 | 0.461 | **−0.206** (−0.315, −0.040) | 0.451 | **−0.216** (−0.352, −0.080) |
| LP4 | 0.948 | 0.915 | −0.032 (−0.079, 0.002) | 0.882 | −0.066 (−0.126, −0.010) |
| LP5 | 0.733 | 0.671 | −0.061 (−0.116, −0.011) | 0.674 | −0.058 (−0.110, −0.007) |

**Findings.** The raw-signal models did not beat the hand-made features on any task: 8 of 10 point estimates favour the features. Six differences have uncorrected 95% CIs below zero. **After Holm correction across all 27 Phase 11/12 tests, only LP3 with MultiRocket remains significant** (−0.216, p_Holm = 0.011; see `reports/phase12_research_level_upgrade.md`). The only positive difference (LP2 MiniRocket, +0.053) is not significant. The correct conclusion is therefore *no evidence of benefit* from the raw-signal models, not that features are generally superior. With very short windows (15 time steps) and small datasets (47–162 records), the physics-informed statistics carry the useful information. This supports the Phase 9 choice of classical feature-based models.

---

## C. Calibrated confidence and prediction sets

**Question.** The dashboard's "confidence" was an uncalibrated probability. Can it be made trustworthy?

**Design** (`phase11/calibration.py`). For the six served classifiers with separate validation and test data (Handover, UR3 grip lost, UR3 protective stop, voraus-AD unseen settings, KUKA, AURSAD):
- **Temperature scaling:** one number T, fitted on validation log-probabilities. It changes confidence only, never the predicted class; this is checked for every test row.
- **Split-conformal prediction sets at 90%:** both the standard (marginal) version and the class-conditional ("Mondrian") version, with one threshold per class. The class-conditional sets are served in the dashboard.
- Caveat: the validation data were also used for model selection in Phases 7/8A, so calibration on them is mildly optimistic. The UCI models were trained on all records and have no held-out calibration data, so they are not covered.

**Results** (test data, `expC_calibration_conformal.csv`, Figure 17):

| Model | T | ECE raw → calibrated | Standard set: coverage / worst class | Class-conditional set: coverage / worst class / mean size |
|---|---|---|---|---|
| Handover outcome | 1.85 | 0.242 → **0.090** | 0.872 / 0.780 | 0.939 / 0.771 / 2.85 of 4 |
| UR3 grip lost | 0.47 | 0.031 → 0.021 | 0.899 / **0.055** | 0.902 / **0.673** / 1.17 of 2 |
| UR3 protective stop | 1.70 | 0.036 → 0.021 | 0.863 / **0.028** | 0.870 / **0.833** / 0.97 of 2 |
| voraus-AD unseen settings | 10.94 | 0.144 → **0.226 (worse)** | 1.000 / 1.000 (8.6 of 10 classes) | 0.732 / **0.000** / 4.25 of 10 |
| KUKA contact | 0.45 | 0.083 → **0.014** | 0.811 / 0.644 | 0.844 / 0.778 / 0.85 of 3 |
| AURSAD screw | 3.36 | 0.261 → **0.076** | 0.897 / 0.700 | 0.883 / 0.858 / 2.61 of 4 |

**Findings.**
1. **Temperature scaling reduces calibration error for 5 of 6 models** (4 of 6 significant after Holm correction: Handover, protective stop, KUKA, AURSAD), by up to 83% (KUKA 0.083 → 0.014). Handover and AURSAD were strongly overconfident (T > 1). KUKA and grip lost were underconfident (T < 1).
2. **Standard conformal sets hide the rare failure class.** They reach about 90% coverage overall, but for UR3 grip-lost rows the set contains "grip lost" only **5.5%** of the time (protective stop: 2.8%). The coverage comes almost entirely from the common normal class. **Class-conditional sets fix this** (67% and 83%), so they are the version served. This is a practical warning for any robot-failure system that reports one overall coverage number.
3. **Under distribution shift, the guarantees fail, and the method makes the failure visible.** For voraus-AD with unseen settings, calibration on validation settings makes the test error worse. Standard sets contain 8.6 of 10 classes, in effect saying "I don't know", and class-conditional coverage falls to 73%, with one class never covered. This agrees with the Phase 8A result (macro F1 0.300) and shows that conformal guarantees hold only when new data resemble the calibration data.
4. **Even after calibration, Handover and AURSAD sets usually contain 2–3 classes.** For these tasks the dashboard now shows most single predictions as **AMBIGUOUS**, which matches their modest macro F1 (0.487, 0.494).
5. Coverage stays below the 90% target for several models (KUKA 0.844, protective stop 0.870). The validation and test partitions are separate groups or blocks of time, so they are not fully exchangeable. Coverage is reported as measured.

---

## D. Anomaly-score percentile (proposed replacement for the severity index)

**Design** (`phase11/anomaly_reference.py`). For each of the 10 served detectors, the score distribution on **held-out normal** data is stored as 101 quantiles:
- Phase 8A detectors: normal validation rows, the same rows that set the q95 thresholds;
- UCI detectors: the out-of-fold normal scores that set the oof_normal_q95 thresholds.

A new score is shown as a percentile: "higher than X% of normal recordings".

**Results** (`expD_anomaly_percentile.csv`):
- **Thresholds sit at the expected percentile.** For all six Phase 8A detectors the threshold is at exactly the 95th reference percentile; for UCI it is between the 93rd and 100th.
- **Median percentile** (normal / anomalous test rows): UR3 54.6 / 65.3, voraus-AD 89.5 / 98.5, AURSAD 32.5 / 67.4, ME-AD tasks 1 / 3 / 7: 74.6 / 100, 29.6 / 66.2, 35.5 / 80.9.
- **The percentile keeps the detector's ranking:** ROC-AUC is equal to the raw score's, except ME-AD task 1 (0.938 vs 1.000). There, percentiles cap at 100 above the largest of only 10 normal reference cycles, which creates ties.

**Interpretation.** Unlike the Experimental Abnormality Severity Index, the percentile works for every detector, has no hand-chosen weights or uncalibrated force scales, and states plainly what it is: a rank against normal data. It is **not** a damage or health measure. The severity index is kept, unchanged and labelled experimental; the percentile is shown next to it.

---

## E. Event-level replay of recorded UR3 cycles

**Design** (`phase11/ur3_replay.py`). Each recorded UR3 CobotOps cycle is replayed row by row (about 1 row per second) through the three frozen UR3 models. An event is a run of consecutive positive labels within a cycle. The metrics:
- **event recall:** at least one alert during the event;
- **latency:** seconds from event onset to the first alert;
- **false alarms per hour:** alert runs that overlap no event.

This is a replay of recorded data, not live monitoring.

**Results** (`expE_ur3_replay_event_metrics.csv`, Figure 18):

| Partition | Event type | Events | Event recall | Median latency | False alarms / hour |
|---|---|---|---|---|---|
| validation | grip lost | 17 | 0.882 | 0 s | 19.7 |
| validation | protective stop | 24 | 0.750 | 0 s | 7.4 |
| validation | abnormal state (detector) | 41 | 0.024 | 0 s | 135.3 |
| test | grip lost | 20 | **0.250** | 0 s | 6.5 |
| test | protective stop | 51 | **0.725** | 0 s | 5.7 |
| test | abnormal state (detector) | 70 | 0.200 | 0 s | 67.1 |

**Findings.**
1. **Protective stops are caught consistently:** 73% of test events, detected in the same row they start (median latency 0 s, 90th percentile about 1 s), with about 6 false alarms per hour.
2. **Grip-loss detection does not hold up:** event recall falls from 0.88 on validation cycles to 0.25 on test cycles (later cycles in time). This is a stronger warning than the row-level macro F1 of 0.597 gave.
3. **The unsupervised abnormal-state detector is not usable as an alarm:** 2–20% event recall with 67–135 false alarms per hour, consistent with its ROC-AUC of 0.583.
4. A latency of 0 s means the model reacts to the same 1 Hz row in which the label changes. This is detection, not early warning, and the data contain no lead time that could support forecasting.

---

## F. voraus-AD: how many labelled samples from new recording settings are needed?

**Design** (`phase11/few_shot_shift.py`, part F).
- For each class, k labelled samples (k = 1, 2, 3, 5) are taken from the held-out test settings and added to the training data. The frozen configuration (same pipeline and hyper-parameters, Random Forest) is refit with them.
- Scoring uses the remaining test samples. 10 random seeds per k.
- k = 0 is the frozen model itself and reproduces 0.300 exactly.
- Because the adaptation samples are removed, each k is scored on a slightly smaller test set (190 → 140 samples).

**Results** (`expF_voraus_fewshot_summary.csv`, Figure 19 left):

| Labelled samples from the new settings | Macro F1 (mean of 10 seeds) | Range over seeds | Accuracy |
|---|---|---|---|
| 0 (frozen model) | 0.300 | – | 0.368 |
| 10 (1 per class) | 0.383 | 0.352–0.408 | 0.466 |
| 20 (2 per class) | 0.492 | 0.445–0.526 | 0.564 |
| 30 (3 per class) | 0.580 | 0.512–0.630 | 0.650 |
| 50 (5 per class) | **0.763** | 0.730–0.821 | 0.824 |

**Finding.** Fifty labelled samples from the new settings (5 per failure class) raise macro F1 from 0.300 to 0.763. This closes about 69% of the gap to the optimistic repeated-settings result (0.975). The failure under unseen settings is therefore mainly a **calibration-to-setting problem** that a small labelled sample can largely fix, not a sign that the signals carry no failure information.

Caveat: the adaptation and evaluation samples come from the same new settings. That is exactly the deployment situation being simulated (label a few runs after installation, then monitor that installation), but it is not generalisation to settings that remain unseen.

## G. ME-AD: can a few healthy cycles of a new operation fix the detector?

**Design** (`phase11/few_shot_shift.py`, part G).
- Anomaly detectors need only normal data, so adaptation needs **no fault labels**. The first k healthy cycles of the new operation (cycle positions 30, 31, …, in the order they would arrive) are used for adaptation and removed from evaluation. k = 2, 5 or 10.
- Methods:
  - **frozen:** the saved detector, unchanged;
  - **renormalise:** the frozen detector, with features standardised using the k new-operation cycles;
  - **refit_pooled:** a new Isolation Forest with the same settings, trained on the training-operation cycles plus the k new cycles;
  - **refit_new_only:** a new Isolation Forest trained on the k new cycles only (k ≥ 5).
- Metric: ROC-AUC on the remaining healthy cycles (40 − k) and all 50 faulty cycles, with a 95% bootstrap CI.

**Results** (ROC-AUC, `expG_me_ad_fewshot.csv`, Figure 19 right):

| Task (unseen operation) | Frozen (k = 0) | Renormalise k = 2 | Renormalise k = 5 | Renormalise k = 10 | Best other method, k = 10 |
|---|---|---|---|---|---|
| 2 | 0.067 | **1.000** | 1.000 | 1.000 | 1.000 (new only) |
| 4 | 0.612 | 0.565 | 0.706 | 0.749 (0.635–0.857) | 0.822 (pooled refit) |
| 5 | 0.433 | 0.630 | **0.787** | 0.799 (0.695–0.889) | 0.730 (new only) |
| 6 | 0.162 | **0.705** | 0.731 | 0.750 (0.629–0.856) | 0.742 (new only) |

For comparison, detectors on operations that were seen in training score 1.000 (task 1), 0.719 (task 3) and 0.822 (task 7).

**Findings.**
1. **Re-standardising the frozen detector with 2–5 healthy cycles of the new operation turns failure into useful detection** on three of four tasks: task 6 0.162 → 0.705, task 5 0.433 → 0.787, task 2 0.067 → 1.000. With 10 cycles, all four unseen-operation tasks score 0.75–1.00, which matches or exceeds the seen-operation tasks. No fault labels are needed.
2. Refitting on pooled data needs more new cycles. With k = 2 it is worse than doing nothing (task 2: AUC 0.000, meaning the scores are perfectly inverted), because two new cycles are swamped by the old operations.
3. **Caveat:** in ME-AD, faulty cycles are the last 50 of a progressive degradation sequence, while the adaptation cycles (30, 31, …) are early. Part of the separation may come from drift along the sequence rather than the fault alone. This is how the dataset defines the task, but an AUC of 1.000 should not be read as a perfect fault detector. Estimates from 2 cycles are also unstable (task 4 drops slightly at k = 2).

**Practical message (F + G).** Both large shift failures in this project shrink sharply with a small amount of data from the new condition: about 50 labelled samples for voraus-AD, and 2–10 unlabelled healthy cycles for ME-AD. A deployment protocol should therefore include a short **commissioning step** that records a few runs on the new setting or operation before monitoring starts.

---

## Summary of what Phase 11 adds

| Limitation from Phase 9/10 | Phase 11 result |
|---|---|
| Cross-robot transfer fails | Quantified the fix: about 32 labelled Kinova trials recover most of the loss; CORAL helps only with zero labels; zero-label transfer is still not achieved |
| "Would deep/raw-signal models do better?" | No, on UCI: MiniRocket and MultiRocket are equal or worse than the features (no task improved; after Holm correction, only LP3 MultiRocket is significantly worse) |
| Confidence is uncalibrated | Temperature scaling (ECE reduced for 5/6 models) plus class-conditional 90% prediction sets in the dashboard; failure under shift made visible |
| Severity index is UCI-only and uncalibrated | Anomaly-score percentile for all 10 detectors, with no damage claim |
| No time-based or "live-like" view | Recorded Replay page and event-level metrics (recall, latency, false alarms per hour) |
| voraus-AD fails on unseen settings (0.300) | 50 labelled samples from the new settings give 0.763 |
| ME-AD detectors fail on unseen operations (0.067–0.612) | Re-standardising with 2–10 healthy cycles of the new operation gives 0.705–1.000 without fault labels |

## Reproduce

```powershell
cd "D:\robot+execution+failures (2)"
python -m pip install aeon==1.6.0        # needed only for Experiment B
python -m phase11.handover_adaptation    # about 30 min on 2 cores
python -m phase11.uci_minirocket         # about 5 min
python -m phase11.calibration
python -m phase11.anomaly_reference
python -m phase11.ur3_replay
python -m phase11.few_shot_shift          # Experiments F and G, about 3 min
python -m phase11.figures
python -m pytest tests\test_phase11.py -q
```

Installing aeon 1.6.0 may change numpy and pandas versions. Install it in a separate virtual environment if you want to keep the tested dashboard environment unchanged.
