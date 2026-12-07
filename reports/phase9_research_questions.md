# Phase 9 Research Questions and Hypotheses

The hypotheses are stated here for the report. Every experiment below was designed and run in Phases 5-8A **before** Phase 9; Phase 9 does not rerun anything. The outcomes are therefore retrospective readings of fixed results, and they are reported as such.

---

## RQ1. How effectively can machine learning classify different robot execution failures?

- **Hypothesis H1:** Standard classifiers on engineered sensor features exceed a majority-class baseline in macro F1 on every classification task.
- **Experiment:** UCI nested CV; Handover frozen test; Phase 8A single test evaluations.
- **Metrics:** macro F1 with 95% CI, balanced accuracy, majority baseline.
- **Support / reject rule:** supported if each task's macro F1 CI lower bound exceeds its baseline macro F1.
- **Outcome:** **Supported for all 11 served tasks.** Lowest margins: voraus-AD unseen settings (CI low 0.119 vs baseline 0.018) and UR3 grip loss (CI low 0.513 vs baseline 0.493). Exceeding a baseline is not the same as being useful: four tasks have macro F1 below 0.5.

## RQ2. How does model performance vary across different robotics datasets?

- **H2:** Performance differs substantially between datasets and between tasks within a dataset.
- **Experiment:** descriptive comparison of the results above. No pooled ranking.
- **Metrics:** macro F1 range; within-dataset task range.
- **Rule:** supported if the range is large relative to CIs.
- **Outcome:** **Supported (descriptively).** Macro F1 runs from 0.300 (voraus-AD unseen) to 0.989 (KUKA). Within UCI it runs from 0.486 (LP2) to 0.968 (LP1). Differences in labels, sample size, recording design and validation protocol prevent attributing the variation to any single cause.

## RQ3. How does recording-condition leakage affect reported failure-diagnosis performance?

- **H3:** Allowing the same recording settings in training and test inflates diagnosis performance.
- **Experiment:** voraus-AD diagnosis with repeated settings (stratified sample split) vs whole settings held out per class. Supporting evidence: UCI exact-hash vs overlap grouping; AURSAD before and after deduplication.
- **Metric:** test macro F1 difference.
- **Rule:** supported if the held-out-settings score is clearly lower with non-overlapping CIs.
- **Outcome:** **Supported.** voraus-AD 0.975 (CI 0.825-0.998) vs 0.300 (CI 0.119-0.337). AURSAD 0.538 before and 0.494 after duplicate removal. For UCI, the hash grouping placed linked records across 423 of 500 splits, yet the score difference was within fold variation: a design defect without measurable inflation.

## RQ4. How well do models generalise across different robot platforms?

- **H4 (null form):** A model trained on one robot performs on another robot as well as a model trained on that robot.
- **Experiment:** Handover HSR ↔ Kinova, with and without target normalisation.
- **Metric:** macro F1 difference with bootstrap CI.
- **Rule:** H4 rejected if the difference CI lies below zero.
- **Outcome:** **H4 rejected in all four cases** (differences -0.395, -0.399, -0.241, -0.147). Cross-robot generalisation was not demonstrated. Robot and sensing differences are confounded (Kinova wrench is simulated from joint torques).

## RQ5. Can anomaly detection identify abnormal executions without labelled failure categories?

- **H5:** Detectors trained only on normal data separate abnormal from normal executions (ROC-AUC > 0.5) with a usable operating point on each dataset.
- **Experiment:** Isolation Forest (fixed in advance) plus two comparison detectors; threshold at q95 of normal validation scores.
- **Metrics:** ROC-AUC, recall, FPR.
- **Rule:** supported per dataset if ROC-AUC is clearly above 0.5 and recall is non-trivial at the fixed threshold.
- **Outcome:** **Partially supported.** Supported for UCI (ROC-AUC 0.984-1.000, FPR ≤ 0.080), voraus-AD (0.720 at FPR 0.341) and ME-AD task 1. Weak for UR3 (0.583, recall 0.106), AURSAD (recall 0.049) and ME-AD tasks 3 and 7 at the fixed threshold. **Rejected** for unseen ME-AD operations (ROC-AUC 0.067-0.612).

## RQ6. Which sensor features contribute most to failure classification?

- **H6:** A small number of signals dominate model dependence in each task.
- **Experiment:** grouped permutation importance (UCI held-out folds; Handover and Phase 8A validation data).
- **Metric:** macro F1 drop when a signal is permuted.
- **Rule:** supported if the top signal's drop clearly exceeds the rest.
- **Outcome:** **Supported in several tasks, not all.** Clear leaders: AURSAD TCP force (0.287 vs 0.098 next), Handover torque magnitude (0.194 vs 0.094), voraus supply voltage (0.186 vs 0.079). In UCI LP1 and LP4 single-feature drops are ≤ 0.011, showing redundancy across correlated features. These are statements about model dependence, not physical causes.

## RQ7. Can heterogeneous datasets be supported through a common dataset-specific prediction architecture?

- **H7:** One interface can route every request to exactly one validated, integrity-checked pipeline and reproduce the reported scores.
- **Experiment:** registry-routed interface; reproduction of saved scores; automated tests; dashboard checks.
- **Metrics:** reproduced results, tests passed, rejection of invalid input.
- **Rule:** supported if all reported scores are reproduced and invalid inputs are rejected.
- **Outcome:** **Supported.** 16 of 16 Phase 8A scores reproduced from saved models; KUKA and AURSAD validation scores reproduced exactly through the dashboard path; 577 tests pass. The architecture supports routing, not shared learning across datasets.
