# Phase 6 Initial Audit

**Status: COMPLETED**

## Handover files

| File | Present | Size (MB) |
|---|---|---|
| class_names.json | Yes | 0.0 |
| wrench_stats.json | Yes | 0.0 |
| datasheet.pdf | Yes | 0.1 |
| sample_training_set.tar.gz | Yes | 59.9 |
| training_labels.tar.gz | Yes | 0.0 |
| training_set.tar.gz | No | NOT EVALUATED |
| val_set.tar.gz | Yes | 1553.5 |
| val_labels.tar.gz | Yes | 0.0 |
| test_set.tar.gz | Yes | 2212.3 |
| test_labels.tar.gz | Yes | 0.0 |

Missing: **training_set.tar.gz**.

## Record counts

| Item | Count |
|---|---|
| Training labels | 337 |
| Available training sensor records | 2 |
| Validation sensor records | 101 |
| Test sensor records | 151 |

## Robot platforms

| Partition | Kinova Gen3 | Toyota HSR |
|---|---|---|
| training | 61 | 276 |
| val | 29 | 72 |
| test | 54 | 97 |

## Failure categories

| Outcome code | Robot to human | Human to robot |
|---|---|---|
| 0 | success | success |
| 1 | no approach | no approach |
| 2 | no grasp | no release |
| 3 | drop | drop |

Code 0 is a successful handover. Codes 1 to 3 are failures.

## Existing components inspected

- `preprocessing/handover_loader.py` and `preprocessing/handover_audit.py` read labels and list archives. They do not check sensor values, so Phase 6 adds the `handover/` package.
- `health_monitoring/prediction_engine.py` supports LP1 to LP5 only. It is unchanged.
- The final UCI pipelines below are unchanged.

| Task | Algorithm | Features | Model identifier |
|---|---|---|---|
| LP1 | Extra_Trees | combined_122 | LP1-Extra_Trees-combined_122-6e8c9092965f |
| LP2 | Gradient_Boosting | combined_122 | LP2-Gradient_Boosting-combined_122-de375704f284 |
| LP3 | Gradient_Boosting | combined_122 | LP3-Gradient_Boosting-combined_122-de375704f284 |
| LP4 | Extra_Trees | statistical_90 | LP4-Extra_Trees-statistical_90-2d07d76dbf19 |
| LP5 | Random_Forest | combined_122 | LP5-Random_Forest-combined_122-37a1c381cc51 |

## Current limitations

- Only 2 of 337 training trials have sensor recordings.
- The labels contain no participant identifiers, so the datasheet's subject-based split cannot be checked independently.
- The datasheet does not state wrench units.
