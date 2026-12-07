# Handover Feature Engineering

**Status: COMPLETED. Features are EXPERIMENTAL and have not been used to train a model.**

Each recording produces 138 features.

| Group | Statistics | Features |
|---|---|---|
| Per-channel statistics (6 channels) | mean, std, min, max, rms, range, integrated_square, peak_abs, total_variation_rate, zero_crossing_rate, mean_crossing_rate, slope | 72 |
| Force and torque magnitude | mean, std, min, max, rms, range, integrated_square, total_variation_rate, slope | 18 |
| 3 equal time windows (8 signals) | mean, std | 48 |

## Streams

| Stream | Decision | Reason |
|---|---|---|
| wrench.npy, wrench_ts.npy | Used | Primary force and torque signal with its timestamps |
| wrench_resampled.npy | Not used | Lower-rate copy of the same signal |
| joint positions, velocities, efforts | Not used yet | Joint sets differ between the two robots |
| human_activity.npy | Excluded | Manual annotation that includes "not released" and "dropped", so it reveals the outcome |
| robot_actions.npy | Excluded | Derived annotation that may reflect the outcome |
| Video, optical flow, I3D features | Out of scope | This stage uses sensor measurements only |
| Trial duration | Excluded | May reflect how recording was stopped |

## Sampling

The wrench stream is irregularly sampled. Each recording is interpolated linearly onto a uniform 100 Hz grid before features are calculated. That rate is a processing choice, not a documented sensor rate.

| Trial | Robot | Outcome | Wrench samples | Duration (s) | Mean rate (Hz) | Median gap (ms) | Largest gap (ms) | Human activity classes present |
|---|---|---|---|---|---|---|---|---|
| training/trial0000 | Kinova Gen3 | drop | 1142 | 11.41 | 99.98 | 0.04 | 48.25 | 0, 1, 2, 4, 6 |
| training/trial0002 | Toyota HSR | no approach | 2327 | 22.56 | 103.09 | 9.40 | 44.68 | 0 |

## Units

The datasheet does not state wrench units, so values are reported in **wrench units (WU)** and are not labelled newtons or newton-metres.

| Statistic | Units |
|---|---|
| mean, std, min, max, rms, range, peak_abs | WU |
| integrated_square | WU² s |
| total_variation_rate, slope | WU/s |
| zero_crossing_rate, mean_crossing_rate | crossings/s |

`integrated_square` is a signal statistic and is not physical energy. Force and torque magnitudes are vector norms of the recorded channels.

## Verification

60 of 60 independently recalculated feature values matched on the two sample training trials. Automated tests also check known sine, ramp, step and irregularly sampled signals.

Features were extracted only from the two sample training trials. They were not extracted from validation or test recordings.
