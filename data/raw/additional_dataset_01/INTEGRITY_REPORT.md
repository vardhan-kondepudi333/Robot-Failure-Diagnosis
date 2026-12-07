# Integrity Report

## UR3 CobotOps (`additional_dataset_01`)

| Check | Result |
|---|---|
| Records used | 7355 |
| Normal observations | 6837 |
| Abnormal observations | 518 |
| Label distribution | {"normal": 6837, "grip_lost": 243, "protective_stop": 278} |
| Robot platform | Universal Robots UR3 |
| Sensor channels | Joint current, joint speed, tool current and joint temperature rows at about 1 Hz |
| Sampling rate | About 1 Hz (timestamps) |
| Missing values | 54 rows removed |
| Duplicate records | 0 exact rows |
| Trial identifiers | Cycle number (264 cycles) |
| Temporal structure | One continuous session |
| Calibration | Not documented |
| Units | Units are not documented by the source, so values are treated as source units. |
| Official partitions | None |
| Partitions used | {"train": 4031, "test": 1887, "val": 1437} |

### Supported experiments

| Experiment | Status |
|---|---|
| supervised classification | SUPPORTED |
| binary anomaly detection | SUPPORTED |
| multiclass failure diagnosis | NOT SUPPORTED |
| severity assessment | NOT SUPPORTED |
| temporal anomaly detection | SUPPORTED |
| cross platform generalisation | NOT SUPPORTED |

## Files

| File | Bytes | SHA-256 | Published MD5 verified |
|---|---|---|---|
| ur3_cobotops.zip | 1767936 | 233334eeb5370e594ea621796ca2d693bd4980cc2bb24fa749b1b633a4993c8d | False |
