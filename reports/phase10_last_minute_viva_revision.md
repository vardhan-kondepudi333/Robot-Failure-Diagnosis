# Last-Minute Viva Revision (read in 5 minutes)

## One-line summary
I compared standard ML for **diagnosing recorded robot failures** on **7 public datasets** with **leakage-aware evaluation**. The main finding is that **the evaluation design changed the conclusions more than the algorithm did**.

## Never say
- "predicts future failures", "RUL", "prognosis achieved"
- "real-time" or "live robot monitoring"
- "the severity index measures damage"
- "works across robots"
- "voraus-AD 0.975" as the result (it is optimistic and not served)

## Numbers to remember

| What | Number |
|---|---|
| Datasets / robot platforms | 7 / 8 (counting UCI's unnamed robot) |
| Tasks | 17 = 11 classification + 6 anomaly (+4 UCI embedded detectors) |
| Macro F1 range (served) | 0.300 (voraus-AD unseen) – 0.989 (KUKA) |
| UCI nested CV, LP1–LP5 | 0.968, 0.486, 0.667, 0.948, 0.733 |
| Handover test | macro F1 0.487 (CI 0.402–0.565), accuracy 0.500, n = 148 |
| UR3 | grip lost 0.597 (accuracy 0.968), protective stop 0.756 |
| voraus-AD | 0.975 (repeated settings, optimistic) → **0.300** (unseen settings) |
| AURSAD | 0.494; 964 duplicate recordings, 60 conflicting pairs; 2,042 → 1,500 |
| Cross-robot (Handover) | HSR→Kinova −0.395 / −0.399; Kinova→HSR −0.241 / −0.147; all CIs < 0 |
| UCI detectors | ROC-AUC 0.984–1.000, FPR 0.038–0.080 |
| ME-AD Isolation Forest | seen tasks 1/3/7: 1.000 / 0.719 / 0.822; unseen tasks 2/4/5/6: 0.067 / 0.612 / 0.433 / 0.162 |
| UR3 vs UR3e domain AUC | 0.998 (the domains are very different) |
| Tests | 577 pass, 0 fail; 17/17 model checksums match |

## Definitions in one breath
- **Diagnosis**: name a failure that already happened. **Prognosis**: forecast a future failure.
- **Leakage**: test information reaching training, which inflates scores.
- **Macro F1**: the average F1 over classes; every class counts equally.
- **Accuracy trap**: UR3 grip lost has accuracy 0.968 but macro F1 0.597.
- **Nested CV**: the inner loop chooses the model and the outer loop measures it (UCI: 5 repeats × 5 folds, inner 3-fold).
- **Random Forest**: many random trees vote. **Extra Trees**: same, with random split thresholds. **Gradient Boosting**: trees added one by one, each fixing the previous errors.
- **Isolation Forest**: learns normal data; unusual points are isolated in fewer random splits. Threshold = 95th percentile of normal validation scores.
- **ROC-AUC**: the chance that an anomaly scores higher than a normal sample (0.5 = random).
- **Permutation importance**: shuffle a signal and measure the macro F1 drop. It shows dependence, not cause.
- **Severity index (ASI)**: 0.4·max|F|/60 + 0.3·Σ|F|²/50000 + 0.3·max|T|/15. UCI only, uncalibrated, experimental.

## Why models differ across robots (Handover)
The robots and grippers differ, and the HSR has a wrist force/torque sensor while the Kinova wrench is simulated from joint torques. The same failure looks different to each.

## Gap and novelty
- **Gap**: in the reviewed literature, each dataset is evaluated alone; leakage-aware splits, fixed detector thresholds and shift tests are not reported together.
- **Novelty**: one honest cross-dataset evaluation, measured effects of evaluation design, data-quality findings, and a verified interface and dashboard. No new algorithm.

## Limitations (say them before they ask)
No prognosis or RUL · offline only · no cross-robot transfer · experimental UCI-only severity · modest scores on Handover, voraus-AD and AURSAD · small data · uncalibrated confidence · Windows run pending.

## Future work
Domain adaptation · temporal and online models · calibration · run-to-failure data · live integration after validation · shared failure taxonomy across robots.
