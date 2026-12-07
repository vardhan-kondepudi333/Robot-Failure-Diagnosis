# Integrity Report

## voraus-AD (`additional_dataset_02`)

| Check | Result |
|---|---|
| Records used | 2122 |
| Normal observations | 1367 |
| Abnormal observations | 755 |
| Label distribution | {"normal_operation": 1367, "axis_weight": 156, "axis_friction": 144, "motor_commutation": 89, "can_weight": 80, "lose_can": 74, "collision_foam": 72, "collision_cable": 48, "wobbling_station": 37, "collision_carton": 22, "invalid_position": 12, "miss_can": 11, "entangled": 10} |
| Robot platform | Yu-Cobot 6-axis collaborative arm |
| Sensor channels | 130 machine signals per time step at 100 Hz |
| Sampling rate | 100 Hz file (recorded at 500 Hz) |
| Missing values | 0 missing signal values |
| Duplicate records | 0 duplicate feature rows |
| Trial identifiers | Sample and setting identifiers |
| Temporal structure | Time series per sample |
| Calibration | Robot controller signals |
| Units | Published per signal: rad, rad/s, rad/s2, Nm, A, V, W, kg m2. |
| Official partitions | Yes: setting 72 trains, all other samples test |
| Partitions used | {"test": 1174, "train": 758, "val": 190} |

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
| voraus-ad-dataset-100hz.parquet | 1115942833 | c90ab1c78af52651b954d41787f7e89d750f0a128b57600b0e5ceec22621f704 | False |
