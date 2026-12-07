# Phase 8A Feature Engineering

Each dataset has its own loader and features, because their sensors, rates and units differ. Existing UCI and Handover feature code was not reused for these datasets. No sensor value was converted to physical units, and values are only described in physical units where the source documents them.

## UR3 CobotOps

- **Module:** `additional_datasets.ur3_cobotops`
- **Features:** For each of 13 signals: the current value, plus the mean and standard deviation of the current and previous 9 rows.
- **Units:** Units are not documented by the source, so values are treated as source units.
- **Cleaning and leakage controls:** see the data dictionary in `data/raw/additional_dataset_01/DATA_DICTIONARY.md`.

| Field | Meaning | Use |
|---|---|---|
| Current_J0..J5 | Joint current | Model input |
| Speed_J0..J5 | Joint speed | Model input |
| Tool_current | Tool current | Model input |
| Temperature_T0, Temperature_J1..J5 | Joint temperature | Excluded because it tracks elapsed session time |
| cycle | Operation cycle | Partition group only |
| Num, Timestamp | Row order and time | Ordering only |
| grip_lost | Grip loss flag | Label |
| Robot_ProtectiveStop | Protective stop flag | Label |

## voraus-AD

- **Module:** `additional_datasets.voraus_ad`
- **Features:** For each of 130 signals: per-sample mean, standard deviation, minimum, maximum and RMS.
- **Units:** Published per signal: rad, rad/s, rad/s2, Nm, A, V, W, kg m2.
- **Cleaning and leakage controls:** see the data dictionary in `data/raw/additional_dataset_02/DATA_DICTIONARY.md`.

| Field | Meaning | Use |
|---|---|---|
| 130 machine signals | Joint, motor, electrical and robot-level signals | Model input |
| sample | Recording identifier | Group only |
| setting | Recording setting | Partition group only |
| anomaly | Anomaly flag | Label |
| category | 12 anomaly types and normal operation | Label |
| time, action, active | Time and program state | Excluded |

## KUKA LWR4+ Joint Torque Collisions

- **Module:** `additional_datasets.kuka_collisions`
- **Features:** For each of 7 joints: mean, standard deviation, minimum, maximum, RMS, range, and the standard deviation and peak of the sample-to-sample change. None depend on where the contact occurs in the window.
- **Units:** Nm, as documented by the source.
- **Cleaning and leakage controls:** see the data dictionary in `data/raw/additional_dataset_03/DATA_DICTIONARY.md`.

| Field | Meaning | Use |
|---|---|---|
| cls-joint-1..7.csv | Accidental collision windows | Input and label |
| ctc-joint-1..7.csv | Intentional contact windows | Input and label |
| fre-joint-1..7.csv | Contact-free windows | Input and label |

## AURSAD

- **Module:** `additional_datasets.aursad`
- **Features:** For each of 21 signals: per-recording mean, standard deviation, minimum, maximum and RMS during tightening.
- **Units:** Not stated in the dataset report, so values are treated as source units.
- **Cleaning and leakage controls:** see the data dictionary in `data/raw/additional_dataset_04/DATA_DICTIONARY.md`.

| Field | Meaning | Use |
|---|---|---|
| actual_current_0..5 | Joint current | Model input |
| actual_TCP_force_0..5 | Tool force and torque | Model input |
| actual_qd_0..5 | Joint velocity | Model input |
| actual_tool_accelerometer_0..2 | Tool acceleration | Model input |
| output registers | Screwdriver outputs | Excluded to avoid direct outcome leakage |
| target_* | Commanded values | Excluded |
| joint_temperatures_*, timestamp | Session-dependent values | Excluded |
| label | 0 normal, 1 damaged screw, 2 extra component, 3 missing screw, 4 damaged plate thread, 5 loosening | Label |
| sample_nr | Recording identifier | Group only |

## ME-AD

- **Module:** `additional_datasets.me_ad`
- **Features:** For each of 6 joints: torque mean, standard deviation, minimum, maximum and RMS, the mean of torque times velocity sign, and velocity and acceleration RMS.
- **Units:** Documented by the source: rad, rad/s, rad/s2 and Nm.
- **Cleaning and leakage controls:** see the data dictionary in `data/raw/additional_dataset_05/DATA_DICTIONARY.md`.

| Field | Meaning | Use |
|---|---|---|
| CSV columns 1-6 | Joint positions (rad) | Read for structure only, not a model input |
| CSV columns 7-12 | Joint velocities (rad/s) | Model input |
| CSV columns 13-18 | Joint accelerations (rad/s2) | Model input and read-error check |
| CSV columns 19-24 | Joint motor torques (Nm) | Model input after the source motor direction correction |
| CSV columns 25-36 | Model-estimated torques in the source scripts | Excluded because the README does not document them |
| Operation code | Motion family, speed and layout | Task definition |
| Cycle order | First 70 healthy, last 50 faulty, others unlabelled | Label rule from the README |
