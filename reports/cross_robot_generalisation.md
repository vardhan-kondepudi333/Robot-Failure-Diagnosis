<!-- phase7-notice -->
> **Phase 7 update:** this Phase 6 report describes the project before the training archive was added. Current results are in `reports/phase7_completion_summary.md`.

# Cross-Robot Generalisation

**Status: NOT EVALUATED. Cross-robot generalisation has not been demonstrated.**

## Platform distribution

Both platforms appear in every partition's labels.

| Partition | Kinova Gen3 | Toyota HSR |
|---|---|---|
| training | 61 | 276 |
| val | 29 | 72 |
| test | 54 | 97 |

| Robot | Task | Outcome | training | val | test |
|---|---|---|---|---|---|
| Kinova Gen3 | human to robot handover | drop | 8 | 4 | 6 |
| Kinova Gen3 | human to robot handover | no approach | 7 | 5 | 6 |
| Kinova Gen3 | human to robot handover | no release | 7 | 4 | 6 |
| Kinova Gen3 | human to robot handover | success | 9 | 4 | 6 |
| Kinova Gen3 | robot to human handover | drop | 8 | 3 | 9 |
| Kinova Gen3 | robot to human handover | no approach | 7 | 3 | 7 |
| Kinova Gen3 | robot to human handover | no grasp | 7 | 3 | 7 |
| Kinova Gen3 | robot to human handover | success | 8 | 3 | 7 |
| Toyota HSR | human to robot handover | drop | 47 | 8 | 11 |
| Toyota HSR | human to robot handover | no approach | 27 | 8 | 11 |
| Toyota HSR | human to robot handover | no release | 38 | 8 | 11 |
| Toyota HSR | human to robot handover | success | 26 | 9 | 16 |
| Toyota HSR | robot to human handover | drop | 36 | 10 | 12 |
| Toyota HSR | robot to human handover | no approach | 28 | 10 | 12 |
| Toyota HSR | robot to human handover | no grasp | 27 | 10 | 12 |
| Toyota HSR | robot to human handover | success | 47 | 9 | 12 |

Toyota HSR has more trials than Kinova Gen3 in every partition.

## Feasibility

| Requirement | Status |
|---|---|
| Both platforms labelled in every partition | COMPLETED |
| Training sensor recordings for each platform | BLOCKED: 1 Kinova Gen3 and 1 Toyota HSR recording are available |
| Performance by platform | NOT EVALUATED |
| Platform-held-out experiment | BLOCKED |
| Domain-shift analysis of features | NOT EVALUATED |

A valid experiment cannot be run now. Using validation or test recordings to train would break the dataset split.

## Published wrench statistics

`wrench_stats.json` shows different signal scales between the platforms. This suggests possible domain shift but does not measure model generalisation. The datasheet also says HSR wrench is sensor-measured while Kinova wrench is simulated from joint torques.

| Robot | Channel | Published mean | Published std |
|---|---|---|---|
| Toyota HSR | Fx | -1.254 | 1.681 |
| Toyota HSR | Fy | -0.786 | 1.134 |
| Toyota HSR | Fz | -1.100 | 2.204 |
| Toyota HSR | Tx | 0.033 | 0.146 |
| Toyota HSR | Ty | -0.051 | 0.151 |
| Toyota HSR | Tz | 0.018 | 0.022 |
| Kinova Gen3 | Fx | -0.088 | 2.279 |
| Kinova Gen3 | Fy | 2.875 | 2.930 |
| Kinova Gen3 | Fz | -2.568 | 3.439 |
| Kinova Gen3 | Tx | 1.388 | 0.457 |
| Kinova Gen3 | Ty | -0.056 | 0.353 |
| Kinova Gen3 | Tz | -0.428 | 0.407 |

## Experiment design once training data is available

1. Train on one platform's training trials only.
2. Tune on the same platform's validation trials.
3. Freeze the pipeline, then test once on the other platform's test trials.
4. Repeat in the opposite direction and report same-platform results alongside.

The smallest training groups by label are:

| Robot | Task | Outcome | Training labels |
|---|---|---|---|
| Kinova Gen3 | human to robot handover | no approach | 7 |
| Kinova Gen3 | human to robot handover | no release | 7 |
| Kinova Gen3 | robot to human handover | no grasp | 7 |
| Kinova Gen3 | robot to human handover | no approach | 7 |
| Kinova Gen3 | robot to human handover | drop | 8 |
