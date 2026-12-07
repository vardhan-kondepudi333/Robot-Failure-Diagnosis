# Cross-Robot Generalisation Results (Phase 7)

**Status: COMPLETED. The result is negative.**

**Cross-robot generalisation was tested and was not demonstrated.** In all four cross-robot tests, macro F1 was significantly lower than a model trained on the target robot.

## Design

- Each source model was trained only on one robot's training trials and selected only on that robot's validation trials.
- Each model was then tested on the other robot's test trials, with no target labels used.
- **No adaptation:** target signals were scaled with the source robot's statistics.
- **Target-normalised:** target signals were scaled with statistics from the target robot's unlabelled training trials.

## Results

| Model | Trials | Accuracy | Macro F1 | Macro F1 95% CI | Balanced accuracy |
|---|---|---|---|---|---|
| Trained on HSR, tested on HSR | 94 | 0.543 | 0.518 | 0.415 to 0.616 | 0.568 |
| Kinova to HSR, no adaptation | 94 | 0.330 | 0.277 | 0.181 to 0.360 | 0.362 |
| Kinova to HSR, target-normalised | 94 | 0.415 | 0.371 | 0.293 to 0.441 | 0.414 |
| Trained on Kinova, tested on Kinova | 54 | 0.574 | 0.529 | 0.400 to 0.635 | 0.565 |
| HSR to Kinova, no adaptation | 54 | 0.259 | 0.134 | 0.071 to 0.209 | 0.269 |
| HSR to Kinova, target-normalised | 54 | 0.222 | 0.131 | 0.075 to 0.193 | 0.203 |

## Difference from the same-robot reference

| Experiment | Compared with | Macro F1 difference | 95% CI |
|---|---|---|---|
| HSR to Kinova, no adaptation | Trained on Kinova, tested on Kinova | -0.395 | -0.526 to -0.259 |
| HSR to Kinova, target-normalised | Trained on Kinova, tested on Kinova | -0.399 | -0.520 to -0.254 |
| Kinova to HSR, no adaptation | Trained on HSR, tested on HSR | -0.241 | -0.348 to -0.131 |
| Kinova to HSR, target-normalised | Trained on HSR, tested on HSR | -0.147 | -0.263 to -0.030 |

## Interpretation limits

- Toyota HSR wrench values come from a wrist sensor, while Kinova Gen3 values are simulated from joint torques. Robot differences and sensing differences cannot be separated here.
- Only two robots were tested, and Kinova has few trials (54 test trials).
