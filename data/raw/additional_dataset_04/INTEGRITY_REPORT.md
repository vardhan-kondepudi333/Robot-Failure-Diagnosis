# Integrity Report

## AURSAD (`additional_dataset_04`)

| Check | Result |
|---|---|
| Records used | 1500 |
| Normal observations | 1079 |
| Abnormal observations | 421 |
| Label distribution | {"normal": 1079, "missing_screw": 195, "damaged_screw": 136, "extra_component": 90} |
| Robot platform | Universal Robots UR3e with OnRobot Screwdriver |
| Sensor channels | 134 robot and screwdriver columns at 100 Hz |
| Sampling rate | 100 Hz |
| Missing values | 0 rows |
| Duplicate records | 964 recordings in exact duplicate pairs; 60 pairs had conflicting labels; 1500 recordings kept |
| Trial identifiers | sample_nr |
| Temporal structure | Time series per sample |
| Calibration | Not documented |
| Units | Not stated in the dataset report, so values are treated as source units. |
| Official partitions | None |
| Partitions used | {"train": 890, "val": 310, "test": 300} |

### Supported experiments

| Experiment | Status |
|---|---|
| supervised classification | SUPPORTED |
| binary anomaly detection | SUPPORTED |
| multiclass failure diagnosis | SUPPORTED |
| severity assessment | NOT SUPPORTED |
| temporal anomaly detection | NOT SUPPORTED |
| cross platform generalisation | NOT SUPPORTED |

## Files

| File | Bytes | SHA-256 | Published MD5 verified |
|---|---|---|---|
| AURSAD.h5 | 6417816949 | 40ae5ce055a7f9cf399f4485bc667c81171013b3742799ed3f28f1e7243c7aea | True |
