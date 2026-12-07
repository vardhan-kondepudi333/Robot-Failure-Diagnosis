# Phase 9 Research Contributions

Categories: **Demonstrated** (supported by completed experiments), **Partial** (supported for part of the claim), **Experimental** (implemented but not validated), **Future research direction** (not achieved).

No novel learning algorithm is claimed. Every model is a standard method: Random Forest, Extra Trees, Gradient Boosting, Histogram Gradient Boosting, Logistic Regression, Isolation Forest, One-Class SVM, Mahalanobis distance.

| ID | Potential contribution | Classification | Supporting evidence | What may be claimed | What may not be claimed |
|---|---|---|---|---|---|
| A | Multi-dataset robotics failure diagnosis architecture | **Demonstrated** (as an engineering architecture) | 7 integrated datasets; registry with checksums; 17 served tasks; 16/16 results reproduced | A reproducible architecture that serves heterogeneous datasets through dataset-specific pipelines | A shared model or representation across datasets |
| B | Dataset-specific ML pipelines | **Demonstrated** | Separate preprocessing modules; data-quality findings (LP overlaps, AURSAD duplicates, flat Handover recordings, ME-AD undocumented columns) | Documented, corrected pipelines and data-quality findings | That the pipelines are optimal |
| C | Leakage-aware evaluation across recording conditions | **Demonstrated** | voraus-AD 0.975 → 0.300; AURSAD 0.538 → 0.494; UCI 423/500 leaking splits under hash grouping vs 0 under overlap grouping; nested CV | Quantified effect of leakage-aware design on reported diagnosis performance | That leakage is fully excluded where no session IDs exist (UCI, KUKA) |
| D | Comparative analysis of multiple robot platforms | **Partial** | Per-dataset results for 7 set-ups; Handover cross-robot; UR3/UR3e domain separability 0.998 | A side-by-side, non-ranked evaluation; a negative cross-robot result | That one algorithm or dataset is better; cross-robot generalisation |
| E | Explainable robot failure diagnosis | **Partial** | Grouped permutation importance on validation / held-out folds; impurity; TreeSHAP; local occlusion in every prediction | Reproducible descriptions of model dependence | Causal or physical explanations; user-validated explanations |
| F | Anomaly detection across heterogeneous robotics datasets | **Partial** | 10 detectors with fixed-threshold operating points; ME-AD controls | Detector behaviour per dataset, including failures | Reliable general-purpose robot anomaly detection |
| G | Unified prediction interface and monitoring dashboard | **Demonstrated** (software) | `registry_interface.py`; 12-page dashboard; 577 tests; live browser run | A tested decision-support tool for recorded data | Live monitoring, real-time use, Windows launch (not yet confirmed) |
| H | Experimental Abnormality Severity Index | **Experimental** | LP3 ordinal tests; constants undocumented; means not monotonic | An experimental index with documented behaviour | Physical severity, damage or remaining useful life |
| I | Failure prognosis / RUL | **Future research direction** | No suitable run-to-failure labels | - | Any prognosis capability |
| J | Cross-robot and cross-dataset transfer | **Future research direction** | All transfers worse; no shared categories | - | Successful transfer |

## Statement of contribution (for the paper)

1. A side-by-side, leakage-aware evaluation of standard classifiers and anomaly detectors on seven public robot failure and anomaly datasets, reported per dataset with group-bootstrap confidence intervals and majority baselines.
2. Quantified evidence that evaluation design changes conclusions: recording-setting hold-out lowers voraus-AD diagnosis from macro F1 0.975 to 0.300; cross-robot transfer on Handover lowers macro F1 by 0.147-0.399; ME-AD detectors fail on unseen operations.
3. Documented data-quality findings in public datasets: duplicated AURSAD recordings with conflicting labels, overlapping UCI task files, flat Handover recordings.
4. A reproducible, integrity-checked, dataset-specific prediction architecture and dashboard that reproduces every reported score.
