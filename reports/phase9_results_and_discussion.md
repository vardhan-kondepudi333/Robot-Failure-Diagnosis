# Phase 9 Results and Discussion

All values come from `phase9_consolidated_results.csv`, which reads the saved Phase 5, 7 and 8A results. Datasets are discussed separately because their scores are not comparable.

## 1. Strong-performing tasks

| Task | Macro F1 | Why it is strong | Caveat |
|---|---|---|---|
| UCI LP1 (approach to grasp) | 0.968 (0.924-0.998) | Collisions and obstructions produce large force/torque deviations; 45 features each separate normal from failure with AUC ≥ 0.95 | 88 records, one undocumented set-up, post-failure windows |
| UCI LP4 (approach to ungrasp) | 0.948 (0.900-0.982) | Three broad classes with distinct wrench patterns | Every LP4 sequence also appears in LP5 |
| KUKA contact classification | 0.989 (0.984-0.993) | Windows are pre-segmented around contact events; joint torque is directly measured in Nm; consistent with the 99.6% reported by the dataset authors [L7] | No session identifiers, so leakage cannot be ruled out; probably optimistic |
| UR3 protective stop | 0.756 (0.711-0.802), ROC-AUC 0.929 | Protective stops change joint currents and speeds at once | Concurrent state flag: the event is detected while it happens, not predicted |

## 2. Weak-performing tasks

| Task | Macro F1 | Likely reasons (from the evidence) |
|---|---|---|
| voraus-AD diagnosis, unseen settings | 0.300 (0.119-0.337) | Class signatures learned in one recording setting do not carry over to new settings; the top signal is supply voltage, which may encode session conditions rather than the fault |
| UCI LP2 (transfer failures) | 0.486 (0.343-0.576) | 47 records across 5 classes (back, front, left, right collision, normal); 43 independent groups |
| Handover outcome | 0.487 (0.402-0.565) | Wrench signals only; success is often confused with drop (25 of 41 successes predicted as drop); much weaker on Kinova (0.350) and robot-to-human trials (0.312) |
| AURSAD screw diagnosis | 0.494 (0.376-0.553) | 68 of 219 normal recordings predicted as damaged screw; only 26 damaged-screw test recordings, and 19 of them predicted normal |
| UR3 grip loss | 0.597 (0.513-0.688) | Rare event (3.3% of rows); accuracy 0.968 is inflated by the majority class |

## 3. Model comparison

Validation leaderboards and the UCI selection-stability analysis show that **no algorithm family is consistently best**. Selected models include Extra Trees (LP1, LP4), Gradient Boosting (LP2, LP3, UR3 protective stop), Random Forest (LP5, UR3 grip loss, voraus-AD, KUKA), Histogram Gradient Boosting (Handover) and Logistic Regression (AURSAD). Across 25 UCI outer folds, 6-13 distinct configurations were chosen per task. Differences between the best families are often within fold-to-fold variation, and selection over-fitting can be as large as differences between algorithms [L26]. The choice of evaluation design changed results far more than the choice of algorithm.

## 4. Failure-class confusion

- **Handover:** success vs drop is the dominant error, and "no grasp or release" is often predicted as "no approach" (17 of 35). Successful and failed handovers can produce similar wrench profiles when the object is not transferred cleanly. Treating every non-success as failure gives F1 0.819, but always predicting failure already gives 0.839. Balanced accuracy (0.578) shows weak separation of successes.
- **voraus-AD unseen settings:** none of the 19 normal-operation test samples are predicted as normal (18 predicted collision_foam). Can-weight samples are all predicted normal, and wobbling-station samples split between collision_foam and collision_carton. Low-magnitude anomalies (can weight, wobbling) resemble normal variation across settings.
- **AURSAD:** confusion is concentrated between normal and damaged screw, whose tightening signatures are similar. Missing screw (33 of 35 correct) is easy because the tightening torque profile is absent.
- **KUKA:** 39 of 2848 free-motion windows are labelled intentional contact and 18 collisions are labelled free motion.

## 5. Anomaly detection limitations

1. **ROC-AUC overstates usefulness.** AURSAD ROC-AUC is 0.660, but at the fixed threshold recall is 0.049. ME-AD task 3 ROC-AUC is 0.719 and recall 0.020.
2. **Normal behaviour shifts.** On voraus-AD, the detectors with high recall flag 87-91% of normal test samples. The normal training setting differs from later recordings.
3. **Unseen operations fail.** ME-AD tasks 2, 4, 5 and 6 reach ROC-AUC 0.067-0.612. Values far below 0.5 mean the faulty cycles look *more* normal than the healthy test cycles, which is a domain shift between operations.
4. **Temporal confounding.** On ME-AD task 1, joints 4 and 6 separate healthy from faulty cycles as well as joint 3 (ROC-AUC 1.000). Because healthy cycles always come first, drift cannot be separated from the induced fault.
5. **Strong UCI detectors** (ROC-AUC 0.984-1.000) reflect a structurally easy task: post-failure windows differ strongly from normal ones, and normal records cluster in a few file blocks.
6. **The pre-fixed detector was not always best.** One-Class SVM or Mahalanobis scored higher ROC-AUC on several tasks. Choosing them after seeing test results would bias the estimate, so the saved detector was kept.

## 6. Severity estimation limitations

The Experimental Abnormality Severity Index separates normal from abnormal UCI windows. On LP3, Spearman correlation with the assumed order ok < slightly_moved < moved < lost is 0.854. However, group means are not strictly increasing (moved 7.72 vs lost 7.47; bootstrap probability of strictly increasing means 0.427). Medians are increasing. The torque term contributes about 76% of the index. The constants have no documented derivation and the inputs are uncalibrated. The index is an experimental abnormality magnitude, not a severity or damage measure, and it applies to UCI only.

## 7. Cross-robot performance degradation

All four Handover transfers are significantly worse than training on the target robot (differences -0.147 to -0.399). Target normalisation helps only from Kinova to HSR. Plausible contributors documented in Phase 7: HSR wrench comes from a wrist sensor while Kinova wrench is simulated from joint torques; the robots perform different handover motions; and Kinova has only 54 test trials. On normal data, UR3 and UR3e joint currents are separable with ROC-AUC 0.998, so even closely related robots occupy different feature distributions. These results agree with the literature's view that domain shift needs explicit adaptation [L16, L28]. No adaptation method was tested.

## 8. Unseen recording-setting results

The voraus-AD result is the clearest single finding. Macro F1 is 0.975 when recording settings are shared between training and test, and 0.300 when whole settings are held out. A random sample-level split would therefore have overstated diagnosis performance by more than three times. This matches the general warning about leakage and non-independent splits [L24, L27]. Three anomaly types recorded under a single setting each could not be tested this way.

## 9. Explainability findings

- **AURSAD:** TCP force dominates (macro F1 drop 0.287), consistent with screwdriving faults altering contact force.
- **Handover:** torque magnitude is the strongest signal (0.194), then Fx, Fz and Tz.
- **KUKA:** joints 4 and 7 dominate (0.132, 0.131).
- **UR3:** joint currents J1/J2 and speed J5 lead for both tasks.
- **voraus-AD:** supply voltage is the top signal (0.186). That is a warning sign. A power-supply signal is unlikely to be the physical fault mechanism for collisions or weights, and it may carry session information. The explanation therefore supports, but does not prove, the session-effect interpretation in section 8.
- **UCI LP1 and LP4:** single-feature drops are ≤ 0.011 because many correlated features carry the same information.

Importance shows what the models depend on. It does not establish physical causation [L22, L23].

## 10. Practical usefulness

- **Useful now:** as an offline, auditable diagnosis aid on recordings similar to the training data. Strong cases are UCI LP1/LP4-type collisions and obstructions, KUKA-type contact classification and UR3 protective stops. It is also useful for teaching and research on evaluation methodology, through the dashboard and reproducible results.
- **Not useful yet:** for new robots, new recording sessions or new operations, where results degrade sharply; for low-magnitude faults (AURSAD damaged screw, voraus can weight); for any forecasting or maintenance scheduling.

## 11. Limitations

See `phase9_limitations_future_work.md`. In short: small or single-set-up datasets, heterogeneous sensors and labels, uncalibrated measurements, confounded cross-robot comparison, recording-setting shift, uncalibrated confidence, an experimental severity index, no pre-failure time series, no RUL, and no live hardware.

## 12. Answer to the research problem

Standard ML methods diagnose recorded robot failures well when the failure produces large, consistent sensor deviations and training and test data come from the same conditions. They do poorly when conditions, operations or robots change. Leakage-aware evaluation design, especially holding out recording settings, changes the conclusions more than algorithm choice does.
