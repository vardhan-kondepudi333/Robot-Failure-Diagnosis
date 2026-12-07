# Final Model Recommendations

## Recommendations by task

| Task | Macro F1 | Macro F1 95% CI | Balanced accuracy | Accuracy |
|---|---|---|---|---|
| LP1 | 0.968 | 0.924 to 0.998 | 0.970 | 0.968 |
| LP2 | 0.486 | 0.343 to 0.576 | 0.485 | 0.609 |
| LP3 | 0.667 | 0.494 to 0.778 | 0.661 | 0.753 |
| LP4 | 0.948 | 0.900 to 0.982 | 0.945 | 0.956 |
| LP5 | 0.733 | 0.684 to 0.772 | 0.731 | 0.738 |

| Task | Recommendation |
|---|---|
| LP1 | Suitable for a research demonstration. |
| LP4 | Suitable for a research demonstration. |
| LP5 | Usable with caution. Collisions in the part and tool are often confused. |
| LP3 | Exploratory only. The `lost` class has 3 records. |
| LP2 | Not reliable for identifying collision direction. |

## Classes with held-out recall below 0.5

| Task | Class | Records | Held-out recall | Held-out precision |
|---|---|---|---|---|
| LP2 | back_col | 7.000 | 0.314 | 0.458 |
| LP2 | front_col | 6.000 | 0.267 | 0.258 |
| LP2 | left_col | 9.000 | 0.444 | 0.364 |
| LP2 | right_col | 5.000 | 0.480 | 0.571 |
| LP3 | slightly_moved | 9.000 | 0.422 | 0.500 |
| LP5 | collision_in_tool | 25.000 | 0.360 | 0.381 |

## Deployment boundaries

- Treat these as post-failure diagnostic models. The UCI windows begin after failure detection, so they cannot predict failures in advance.
- Do not report remaining useful life. The data contain no run-to-failure sequences.
- Do not apply these models to another robot or sensor without new validation data.
- Treat prediction confidence as an uncalibrated model output.
- Keep a person in the loop when the classifier and anomaly detector disagree.
