# ME-AD Evaluation

**Status: COMPLETED. The results do not prove that the joint 3 fault itself was detected.**

ME-AD records a Mitsubishi RV-7FM arm while lubricant gradually escapes from the joint 3 actuator. The pipeline read 1840 raw CSV recordings directly from the archive. It loaded 0 pickle files and executed 0 archive scripts.

## Design

- **Labels:** the README defines the first 70 cycles of each operation as healthy and the last 50 as faulty. Other cycles have no label.
- **Training:** cycles 1 to 20 of the task's training operations.
- **Threshold:** the 95th percentile of normal scores from cycles 21 to 30 of the training operations.
- **Test:** healthy cycles 31 to 70 and the last 50 faulty cycles of the task's test operations.
- **Difference from the source tasks:** cycles 21 to 30 set the threshold, so the healthy test set has 40 cycles instead of 50.

## Results

| Task | Detector | Precision | Recall | F1 | False-positive rate | ROC-AUC |
|---|---|---|---|---|---|---|
| Task 1 | Isolation_Forest (saved) | 0.862 | 1.000 | 0.926 | 0.200 | 1.000 |
| Task 1 | One_Class_SVM | 0.714 | 1.000 | 0.833 | 0.500 | 1.000 |
| Task 1 | Mahalanobis | 0.694 | 1.000 | 0.820 | 0.550 | 1.000 |
| Task 2 | Isolation_Forest (saved) | 0.556 | 1.000 | 0.714 | 1.000 | 0.067 |
| Task 2 | One_Class_SVM | 0.556 | 1.000 | 0.714 | 1.000 | 0.500 |
| Task 2 | Mahalanobis | 0.556 | 1.000 | 0.714 | 1.000 | 0.076 |
| Task 3 | Isolation_Forest (saved) | 0.333 | 0.020 | 0.038 | 0.050 | 0.719 |
| Task 3 | One_Class_SVM | 0.877 | 1.000 | 0.935 | 0.175 | 0.977 |
| Task 3 | Mahalanobis | 0.833 | 1.000 | 0.909 | 0.250 | 0.975 |
| Task 4 | Isolation_Forest (saved) | 0.575 | 0.920 | 0.708 | 0.850 | 0.612 |
| Task 4 | One_Class_SVM | 0.556 | 1.000 | 0.714 | 1.000 | 0.997 |
| Task 4 | Mahalanobis | 0.556 | 1.000 | 0.714 | 1.000 | 0.996 |
| Task 5 | Isolation_Forest (saved) | 0.556 | 1.000 | 0.714 | 1.000 | 0.433 |
| Task 5 | One_Class_SVM | 0.556 | 1.000 | 0.714 | 1.000 | 0.500 |
| Task 5 | Mahalanobis | 0.556 | 1.000 | 0.714 | 1.000 | 0.417 |
| Task 6 | Isolation_Forest (saved) | 0.556 | 1.000 | 0.714 | 1.000 | 0.162 |
| Task 6 | One_Class_SVM | 0.556 | 1.000 | 0.714 | 1.000 | 0.500 |
| Task 6 | Mahalanobis | 0.556 | 1.000 | 0.714 | 1.000 | 0.468 |
| Task 7 | Isolation_Forest (saved) | 1.000 | 0.220 | 0.361 | 0.000 | 0.822 |
| Task 7 | One_Class_SVM | 0.889 | 0.960 | 0.923 | 0.150 | 0.974 |
| Task 7 | Mahalanobis | 0.857 | 0.960 | 0.906 | 0.200 | 0.981 |

Tasks 1, 3 and 7 test the same operations used in training. Tasks 2, 4, 5 and 6 test unseen operations. Isolation Forest was chosen in advance as the saved model, so test results did not select a detector.

## Controls

| Task | Joint 1 | Joint 2 | Joint 3 | Joint 4 | Joint 5 | Joint 6 | Healthy drift control |
|---|---|---|---|---|---|---|---|
| Task 1 | 0.992 | 0.950 | 1.000 | 1.000 | 0.997 | 1.000 | 0.755 |
| Task 2 | 0.713 | 0.300 | 0.910 | 0.000 | 0.649 | 0.982 | 0.558 |
| Task 3 | 0.540 | 0.617 | 0.711 | 0.773 | 0.758 | 0.661 | 0.464 |
| Task 4 | 0.440 | 0.381 | 0.443 | 0.368 | 0.849 | 0.497 | 0.390 |
| Task 5 | 0.463 | 0.632 | 0.341 | 0.500 | 0.696 | 0.348 | 0.427 |
| Task 6 | 0.526 | 0.418 | 0.225 | 0.490 | 0.680 | 0.354 | 0.443 |
| Task 7 | 0.640 | 0.659 | 0.671 | 0.834 | 0.837 | 0.547 | 0.482 |

Joint columns show the ROC-AUC of an Isolation Forest given only that joint's features. The drift control compares healthy cycles 46 to 70 with healthy cycles 21 to 45, so a value near 0.5 means little drift among healthy cycles.

## Interpretation

- Task 1 reaches ROC-AUC 1.000, but joints 4 and 6 reach the same score, so the separation is not specific to joint 3.
- Healthy cycles always precede faulty cycles, so warm-up, wear and other time effects cannot be fully separated from the induced fault.
- Detectors do not transfer reliably to unseen operations. Tasks 2, 4, 5 and 6 are therefore not served by the registry.
- On Task 1, the saved detector's score rises weakly across 78 unlabelled intermediate cycles (Spearman rho 0.341). This is descriptive and is not a remaining useful life estimate.

## Data notes

- The README describes 24 CSV columns, while the files contain 36. Columns 25 to 36 are undocumented in the README and were excluded.
- The Zenodo record lists CC BY-SA 4.0, while the licence section inside the archive is an unfilled placeholder. Helper scripts carry confidential copyright headers and were neither run nor copied. Confirm the licence with the authors before redistributing this data.
