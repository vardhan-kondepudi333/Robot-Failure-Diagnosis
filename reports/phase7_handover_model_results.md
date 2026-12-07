# Handover Model Results (Phase 7)

**Status: COMPLETED. The frozen model was evaluated once on the test partition.**

## Result

Macro F1 on the test partition is **0.487** (95% CI 0.402 to 0.565), and accuracy is **0.500** on 148 trials. Random guessing across four balanced outcomes gives about 0.25. The selected model scored above all three baselines, because its macro F1 interval lies entirely above theirs.

This is a moderate result. Use it as evidence that wrench signals carry outcome information, not as evidence of a deployable handover monitor.

| Model | Trials | Accuracy | Macro F1 | Macro F1 95% CI | Balanced accuracy |
|---|---|---|---|---|---|
| Selected model (both robots) | 148 | 0.500 | 0.487 | 0.402 to 0.565 | 0.507 |
| Baseline: most frequent class | 148 | 0.257 | 0.102 | 0.080 to 0.124 | 0.250 |
| Baseline: task and robot only | 148 | 0.243 | 0.199 | 0.140 to 0.256 | 0.239 |
| Baseline: duration, task and robot | 148 | 0.291 | 0.245 | 0.181 to 0.305 | 0.302 |

Test coverage: 148 of 151 labelled trials were scored. Counting the 3 excluded recordings as wrong gives accuracy 0.490.

## Results by outcome

| Outcome | Precision | Recall | F1 | Trials |
|---|---|---|---|---|
| success | 0.478 | 0.268 | 0.344 | 41 |
| no approach | 0.490 | 0.706 | 0.578 | 34 |
| no grasp or release | 0.650 | 0.371 | 0.473 | 35 |
| drop | 0.464 | 0.684 | 0.553 | 38 |

## Confusion matrix

| True outcome | predicted: success | predicted: no approach | predicted: no grasp or release | predicted: drop |
|---|---|---|---|---|
| true: success | 11 | 2 | 3 | 25 |
| true: no approach | 3 | 24 | 4 | 3 |
| true: no grasp or release | 3 | 17 | 13 | 2 |
| true: drop | 6 | 6 | 0 | 26 |

## Failure detection

Treating every non-success outcome as a failure gives F1 0.819 and balanced accuracy 0.578. Always predicting failure already gives F1 0.839, because most trials are failures. Balanced accuracy is therefore the meaningful figure, and it shows only weak separation of successful handovers.

## Results by robot and task

| Group | Trials | Accuracy | Macro F1 | Macro F1 95% CI |
|---|---|---|---|---|
| robot: Kinova Gen3 | 54 | 0.370 | 0.350 | 0.217 to 0.474 |
| robot: Toyota HSR | 94 | 0.574 | 0.546 | 0.444 to 0.644 |
| task: human to robot handover | 73 | 0.616 | 0.619 | 0.500 to 0.714 |
| task: robot to human handover | 75 | 0.387 | 0.312 | 0.221 to 0.389 |

## How the model was chosen

- **Input:** 130 wrench features, the handover task and the robot type.
- **Target:** four outcomes: success, no approach, no grasp or release, and drop.
- **Training:** 327 trials from the training partition only.
- **Selection:** 34 configurations ranked by macro F1 on 100 validation trials.
- **Selected:** Hist_Gradient_Boosting with {'learning_rate': 0.03, 'max_depth': 3}, using per_robot scaling. Validation macro F1 was 0.575, which is optimistic because validation data chose the model.
- **Model identifier:** `HANDOVER-Hist_Gradient_Boosting-253249f9f5c0`

Keeping all 138 features scored 0.605 on validation. The 8 `integrated_square` features were still excluded as decided beforehand, because they grow with recording length.

## Signals that mattered most

Measured on validation data by shuffling all features of one signal together.

| Signal | Macro F1 drop | SD |
|---|---|---|
| T_magnitude | 0.194 | 0.033 |
| Fx | 0.094 | 0.024 |
| Fz | 0.089 | 0.035 |
| Tz | 0.085 | 0.023 |
| Ty | 0.061 | 0.026 |
| Fy | 0.057 | 0.026 |
| F_magnitude | 0.053 | 0.017 |
| Tx | 0.044 | 0.022 |
