# Integrity Report

## ME-AD (`additional_dataset_05`)

| Check | Result |
|---|---|
| Records used | 120 |
| Normal observations | 70 |
| Abnormal observations | 50 |
| Label distribution | {"healthy": 70, "faulty": 50} |
| Robot platform | Mitsubishi Electric RV-7FM-D1-S15 6-axis arm |
| Sensor channels | Joint position, velocity, acceleration and motor torque per cycle at about 281 Hz |
| Sampling rate | About 281 Hz (0.003555 s) |
| Missing values | 0 rows in 1840 parsed recordings |
| Duplicate records | 0 of 28824 CSV files share a checksum and size; 0 duplicates among parsed recordings |
| Trial identifiers | Operation code and cycle order |
| Temporal structure | Ordered cycles under progressive degradation |
| Calibration | Not documented |
| Units | Documented by the source: rad, rad/s, rad/s2 and Nm. |
| Official partitions | Yes: 7 suggested tasks (first 20 cycles train, cycles 21-70 healthy, last 50 faulty) |
| Partitions used | {"test": 90, "train": 20, "val": 10} |

### Supported experiments

| Experiment | Status |
|---|---|
| supervised classification | NOT SUPPORTED |
| binary anomaly detection | SUPPORTED |
| multiclass failure diagnosis | NOT SUPPORTED |
| severity assessment | NOT SUPPORTED |
| temporal anomaly detection | SUPPORTED |
| cross platform generalisation | NOT SUPPORTED |

## Files

| File | Bytes | SHA-256 | Published MD5 verified |
|---|---|---|---|
| ME-AD.zip | 10788420015 | 9aff56287761c5d90bd1db9239c0d5700291c8965d7ab350fbd3be3aeb5e627d | True |
