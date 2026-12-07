# Handover Dataset Readiness

## Result

**The Handover dataset is currently usable for data inspection and format checks only.** Supervised training is blocked because `training_set.tar.gz` is missing. No Handover model was trained, and cross-robot generalisation has not been demonstrated.

## What exists

| Split | Sensor archive | Label files | Trials with sensor files | Labels with sensor files | Labels missing sensor files | Sensor trials missing labels | Trials missing required streams |
|---|---|---|---|---|---|---|---|
| training | sample_training_set.tar.gz | 337 | 2 | 2 | 335 | 0 | 0 |
| val | val_set.tar.gz | 101 | 101 | 101 | 0 | 0 | 0 |
| test | test_set.tar.gz | 151 | 151 | 151 | 0 | 0 | 0 |

| Split | Robot | Labelled trials | Trials with sensor files |
|---|---|---|---|
| test | Kinova Gen3 | 54 | 54 |
| test | Toyota HSR | 97 | 97 |
| training | Kinova Gen3 | 61 | 1 |
| training | Toyota HSR | 276 | 1 |
| val | Kinova Gen3 | 29 | 29 |
| val | Toyota HSR | 72 | 72 |

The 335 training trials with labels but no sensor files are listed in `reports/phase5_artifacts/handover_missing_training_trials.csv`.

## Sample training trials

| Trial | Wrench shape | Non-finite wrench values | Robot | Task | Outcome code |
|---|---|---|---|---|---|
| trial0000 | (1142, 6) | 0 | Kinova Gen3 | human to robot handover | 3 |
| trial0002 | (2327, 6) | 0 | Toyota HSR | robot to human handover | 1 |

Each sample trial's `task_info.json` matches its label file for robot and task.

## Trial IDs

| Split A | Split B | Shared trial IDs | Shared IDs with different metadata |
|---|---|---|---|
| training | val | 101 | 96 |
| training | test | 151 | 136 |
| val | test | 101 | 99 |

Trial IDs repeat across splits and usually describe different trials. A trial must be identified by split and ID together.

## What is possible now

| Activity | Status | Reason |
|---|---|---|
| Inspect metadata and label distributions | Possible | All label files are present |
| Check the format of sample trials | Possible | Two complete training trials are present |
| Build and test a data loader | Possible | Sample trials can be used without touching held-out data |
| Supervised model training | Blocked | Only 2 of 337 training trials have sensor files |
| Hyperparameter tuning on validation data | Blocked | No valid trained model exists to tune |
| Final test evaluation | Blocked | Test data must stay untouched until a model is final |
| Cross-robot generalisation claim | Not demonstrated | No cross-robot experiment has been run |

Validation and test data must not be repurposed as training data. Doing so would remove the only held-out evidence for this dataset.
