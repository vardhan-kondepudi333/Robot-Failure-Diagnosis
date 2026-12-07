# Phase 8A Leakage Audit

## Grouping strategy by dataset

| Dataset | Group used for splitting | Why |
|---|---|---|
| UR3 CobotOps | Whole operation cycles in time order | The question is whether events in later recordings are detected, so later cycles never train a model. |
| voraus-AD | Whole recording settings held out per class | Each setting is one recording condition. Repeating settings in training and test raised macro F1 from 0.300 to 0.975. |
| KUKA LWR4+ Joint Torque Collisions | Consecutive blocks of 50 windows in file order | No session identifiers are published. Blocks keep neighbouring windows together, but session leakage cannot be ruled out. |
| AURSAD | Consecutive blocks of 10 recordings per class in time order | Recordings were deduplicated first, because exact copies would otherwise appear in different partitions. |
| ME-AD | Cycle ranges defined by the dataset README | Training, threshold and test cycles never overlap, and unlabelled middle cycles are never scored. |

## Checks run

| Check | Result |
|---|---|
| Exact duplicate recordings, AURSAD | 964 recordings in duplicate pairs, 60 pairs with conflicting labels. All conflicting copies and redundant copies were removed before splitting. |
| Exact duplicate windows, KUKA | 0 |
| Duplicate feature rows, voraus-AD | 0 |
| Duplicate CSV files, ME-AD | 0 of 28824 share a checksum and size |
| Row-reordered copies across partitions | Test rows whose order-invariant statistics equal a training row: voraus-AD 0, KUKA LWR4+ Joint Torque Collisions 0, AURSAD 0, ME-AD 0 |
| Time-shifted overlap between consecutive KUKA windows | 1 of 28638 pairs share an exact 32-sample sequence; 0 of them cross a partition boundary |
| Preprocessing fitted on training rows only | 6 of 6 classification pipelines have imputer medians equal to training medians |
| Recording-setting leakage, voraus-AD | Unseen settings: macro F1 0.300. Repeated settings: 0.975. Only 0.300 is reported as performance. |
| Robot identity leakage | Not applicable: each additional dataset has one robot. |
| Target-derived inputs | Excluded: UR3 temperature, cycle and time; voraus time, action and program state; AURSAD screwdriver registers, commanded values, temperatures and recording length; ME-AD undocumented model-estimated torque columns. |
| Temporal ordering, UR3 CobotOps and AURSAD | Later recordings are only in validation or test. |
| Temporal confounding, ME-AD | Healthy cycles always precede faulty cycles. Drift controls and per-joint checks are reported in reports/phase8a_me_ad_evaluation.md. |
| Test-set tuning | Models were selected on validation data. Reported scores were reproduced from saved models: 16 of 16 reproduced exactly |

## Discrepancies between preliminary and final results

- **voraus-AD diagnosis:** the first result, 0.975, came from a split that repeated recording settings. The final result, on unseen settings, is 0.300.
- **AURSAD diagnosis:** the first result, 0.538, was computed before duplicate recordings were found. It was discarded, and the final result after removing them is 0.494.
- **KUKA, UR3 CobotOps and ME-AD:** no preliminary result was replaced.
