# Phase 8A Dataset Integrity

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

## KUKA LWR4+ Joint Torque Collisions (`additional_dataset_03`)

| Check | Result |
|---|---|
| Records used | 28641 |
| Normal observations | 14098 |
| Abnormal observations | 14543 |
| Label distribution | {"free_motion": 14098, "intentional_contact": 7583, "accidental_collision": 6960} |
| Robot platform | KUKA LWR4+ 7-axis arm |
| Sensor channels | External joint torque windows, 7 joints by 1024 samples |
| Sampling rate | 1 kHz |
| Missing values | 0: every window was checked for non-finite values |
| Duplicate records | 0 duplicate windows |
| Trial identifiers | None published |
| Temporal structure | Fixed 1.024 s windows |
| Calibration | Robot joint torque sensors; calibration details not documented |
| Units | Nm, as documented by the source. |
| Official partitions | None |
| Partitions used | {"train": 17200, "test": 5741, "val": 5700} |

### Supported experiments

| Experiment | Status |
|---|---|
| supervised classification | SUPPORTED |
| binary anomaly detection | NOT SUPPORTED |
| multiclass failure diagnosis | SUPPORTED |
| severity assessment | NOT SUPPORTED |
| temporal anomaly detection | NOT SUPPORTED |
| cross platform generalisation | NOT SUPPORTED |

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
