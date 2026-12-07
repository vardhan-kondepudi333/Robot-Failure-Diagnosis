# Phase 9 Limitations and Future Work

## Part A. Limitations of the completed work

| # | Limitation | Evidence | Consequence |
|---|---|---|---|
| 1 | **Limited dataset sizes** | UCI LP2/LP3 47 records (43 groups); ME-AD 20 normal training cycles per task; Handover Kinova 54 test trials; voraus-AD unseen-settings test 190 samples | Wide confidence intervals (voraus 0.119-0.337; LP3 0.494-0.778) |
| 2 | **Heterogeneous sensor formats** | 15x6 counts; variable-length wrench; 1 Hz currents; 100 Hz controller signals; 1 kHz torques; ~281 Hz torques | No shared feature space; models cannot be pooled |
| 3 | **Different failure definitions** | No failure category is shared across robots (`cross_dataset_experiments.csv`) | Cross-dataset failure transfer NOT SUPPORTED |
| 4 | **Uncalibrated or undocumented measurements** | UCI counts; Handover wrench units undocumented; UR3 and AURSAD units not stated | No physical interpretation of features or the severity index |
| 5 | **Cross-robot generalisation** | Handover differences -0.147 to -0.399; robot and sensing confounded | Models must not be deployed on another robot |
| 6 | **Recording-setting domain shift** | voraus-AD 0.975 → 0.300; ME-AD unseen operations ROC-AUC 0.067-0.612 | Results hold only for conditions like the training data |
| 7 | **Uncalibrated prediction confidence** | All probabilities are raw classifier outputs; no calibration study | Confidence values must not be read as probabilities of correctness |
| 8 | **Experimental severity index** | Constants undocumented; LP3 means not monotonic | Not a severity, damage or RUL measure; UCI only |
| 9 | **No pre-failure time series** | UCI windows are post-failure; Handover, voraus, KUKA and AURSAD are completed episodes; UR3 labels are concurrent | Prediction of failures in advance is impossible with these data |
| 10 | **No validated remaining-useful-life model** | ME-AD has a progressive fault but no RUL ground truth; task-1 score trend only descriptive (Spearman 0.341) | RUL not claimed |
| 11 | **No live hardware integration** | Dashboard reads recorded files | No real-time latency, robustness or safety evidence |
| 12 | Possible residual session leakage | UCI and KUKA lack session identifiers | KUKA 0.989 probably optimistic |
| 13 | Temporal confounding | ME-AD healthy cycles precede faulty ones; unrelated joints separate as well as joint 3 | ME-AD detection not shown to be fault-specific |
| 14 | Summary-statistic features | Temporal order inside a window is mostly discarded | Possible lost information; deep temporal models untested |
| 15 | Single random seed for most fits | Seed 42 throughout Phase 8A | Variance from model randomness not quantified |
| 16 | Windows launch of dashboard not yet confirmed | Phase 8B tested on Linux | Must be checked on the target machine |
| 17 | Licences | voraus-AD non-commercial; ME-AD licence placeholder in archive | Redistribution limits |

## Part B. Proposed future work (not done)

| Direction | What it would address | Required data or method | Suggested first experiment |
|---|---|---|---|
| **Domain adaptation** | Limitations 5, 6 | Unlabelled target data; adaptation methods surveyed in [L28] | Handover HSR→Kinova with feature alignment, compared against the existing target-normalised baseline |
| **Transfer learning** | Small datasets (1) | Pre-training on larger related data | Pre-train on voraus-AD normal data, fine-tune on settings held out |
| **Temporal deep learning** | Limitation 14 | Raw time series [L29]; enough samples | 1D-CNN or LSTM on KUKA windows and voraus samples under the same partitions |
| **Online anomaly detection** | Limitations 9, 11 | Streaming data; temporal detectors such as LSTM-VAE [L11] | Replay voraus-AD samples as streams; measure detection delay |
| **Sensor calibration** | Limitations 4, 8 | Calibration metadata or new recordings | Calibrate a wrist F/T sensor and re-express the severity terms in N and N·m |
| **Failure forecasting with run-to-failure data** | Limitations 9, 10 | Datasets with degradation to failure and RUL labels | Use ME-AD unlabelled middle cycles with an explicit forecasting target only if RUL ground truth becomes available |
| **Live robot integration** | Limitation 11 | ROS or vendor interface; hardware access; safety review | Read-only monitoring on a lab robot with logged ground truth |
| **Cross-platform model adaptation** | Limitations 2, 3, 5 | A shared failure taxonomy recorded on two or more robots | Record the same failure types on two arms with the same sensor |
| **Confidence calibration** | Limitation 7 | Validation-set calibration (e.g. isotonic or temperature scaling) | Report reliability diagrams per task |
| **Repeated-seed and statistical comparisons** | Limitation 15 | Compute time | Repeat Phase 8A fits over seeds; paired tests between families within each dataset |
| **Confirm data-quality findings with dataset authors** | Section G2 of the gap report | Contact maintainers | Share the AURSAD duplicate list and the ME-AD column discrepancy |

## Part C. Completed vs proposed

| Completed (Phases 1-8B) | Proposed (not done) |
|---|---|
| Seven dataset pipelines, audits and leakage controls | Shared representation across datasets |
| Classifiers and detectors per dataset, frozen and verified | Deep temporal models; domain adaptation |
| Nested CV, held-out, unseen-setting, unseen-operation and cross-robot evaluations | Transfer that succeeds across robots |
| Experimental UCI severity index with ordinal tests | Calibrated severity; RUL |
| Permutation, impurity, TreeSHAP and occlusion explanations | User studies; causal validation |
| Unified interface and dashboard on recorded data | Live, real-time monitoring |
