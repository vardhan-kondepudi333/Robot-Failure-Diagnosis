"""Documented facts, supported experiments and limitations for each Phase 8A dataset."""
from __future__ import annotations

import re

FAILURE_CATEGORIES = {
    'additional_dataset_01': ['grip_lost', 'protective_stop'],
    'additional_dataset_02': ['axis_friction', 'axis_weight', 'collision_foam', 'collision_cable', 'collision_carton', 'miss_can', 'lose_can', 'can_weight', 'entangled', 'invalid_position', 'motor_commutation', 'wobbling_station'],
    'additional_dataset_03': ['accidental_collision', 'intentional_contact'],
    'additional_dataset_04': ['damaged_screw', 'extra_component', 'missing_screw'],
    'additional_dataset_05': ['joint_3_lubricant_loss (faulty cycles)'],
}


def signal_group(dataset_id: str, name: str) -> str:
    """Map a feature name to the sensor signal it summarises."""
    if dataset_id == 'additional_dataset_01':
        return name.split('_roll')[0]
    if dataset_id in ('additional_dataset_03', 'additional_dataset_05'):
        return name.split('_')[0]
    return re.sub(r'_\d+$', '', re.sub(r'_(mean|std|min|max|rms)$', '', name))

S, N = 'SUPPORTED', 'NOT SUPPORTED'
CAPABILITIES = ('supervised_classification', 'binary_anomaly_detection', 'multiclass_failure_diagnosis', 'severity_assessment', 'temporal_anomaly_detection', 'cross_platform_generalisation')

PROFILES = {
    'additional_dataset_01': {
        'name': 'UR3 CobotOps', 'citation': 'Tyrovolas, M., Aliev, K., Antonelli, D., and Stylios, C. (2024). UR3 CobotOps [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5J891',
        'source': 'https://archive.ics.uci.edu/dataset/963/ur3+cobotops', 'license': 'CC BY 4.0', 'robot': 'Universal Robots UR3', 'sensor_format': 'Joint current, joint speed, tool current and joint temperature rows at about 1 Hz',
        'preprocessing_module': 'additional_datasets.ur3_cobotops', 'sampling_rate': 'About 1 Hz (timestamps)', 'units': 'Units are not documented by the source, so values are treated as source units.', 'calibration': 'Not documented', 'trial_ids': 'Cycle number (264 cycles)', 'temporal': 'One continuous session', 'official_split': 'None',
        'capabilities': {'supervised_classification': S, 'binary_anomaly_detection': S, 'multiclass_failure_diagnosis': N, 'severity_assessment': N, 'temporal_anomaly_detection': S, 'cross_platform_generalisation': N},
        'dictionary': [('Current_J0..J5', 'Joint current', 'Model input'), ('Speed_J0..J5', 'Joint speed', 'Model input'), ('Tool_current', 'Tool current', 'Model input'), ('Temperature_T0, Temperature_J1..J5', 'Joint temperature', 'Excluded because it tracks elapsed session time'), ('cycle', 'Operation cycle', 'Partition group only'), ('Num, Timestamp', 'Row order and time', 'Ordering only'), ('grip_lost', 'Grip loss flag', 'Label'), ('Robot_ProtectiveStop', 'Protective stop flag', 'Label')],
        'features': 'For each of 13 signals: the current value, plus the mean and standard deviation of the current and previous 9 rows.',
        'limitations': ['One robot and one session.', 'Labels are concurrent state flags, so the models detect events and do not predict them.', 'Sensor units are undocumented.']},
    'additional_dataset_02': {
        'name': 'voraus-AD', 'citation': 'Brockmann, J. T., Rudolph, M., Rosenhahn, B., and Wandt, B. (2023). The voraus-AD Dataset for Anomaly Detection in Robot Applications. IEEE Transactions on Robotics.',
        'source': 'https://github.com/vorausrobotik/voraus-ad-dataset', 'license': 'CC BY-NC-SA 4.0 (non-commercial use only)', 'robot': 'Yu-Cobot 6-axis collaborative arm', 'sensor_format': '130 machine signals per time step at 100 Hz',
        'preprocessing_module': 'additional_datasets.voraus_ad', 'sampling_rate': '100 Hz file (recorded at 500 Hz)', 'units': 'Published per signal: rad, rad/s, rad/s2, Nm, A, V, W, kg m2.', 'calibration': 'Robot controller signals', 'trial_ids': 'Sample and setting identifiers', 'temporal': 'Time series per sample', 'official_split': 'Yes: setting 72 trains, all other samples test',
        'capabilities': {'supervised_classification': S, 'binary_anomaly_detection': S, 'multiclass_failure_diagnosis': S, 'severity_assessment': N, 'temporal_anomaly_detection': N, 'cross_platform_generalisation': N},
        'dictionary': [('130 machine signals', 'Joint, motor, electrical and robot-level signals', 'Model input'), ('sample', 'Recording identifier', 'Group only'), ('setting', 'Recording setting', 'Partition group only'), ('anomaly', 'Anomaly flag', 'Label'), ('category', '12 anomaly types and normal operation', 'Label'), ('time, action, active', 'Time and program state', 'Excluded')],
        'features': 'For each of 130 signals: per-sample mean, standard deviation, minimum, maximum and RMS.',
        'limitations': ['One robot and one pick-and-place program.', 'Results drop sharply when recording settings are unseen, so session effects strongly influence diagnosis.', 'Three anomaly types were recorded under one setting each and cannot be tested on unseen settings.', 'The licence does not allow commercial use.']},
    'additional_dataset_03': {
        'name': 'KUKA LWR4+ Joint Torque Collisions', 'citation': 'Zhang, Z. (2022). The Robot Joint Torque Measurements for Accidental Collisions and Intentional Contacts. Zenodo. https://doi.org/10.5281/zenodo.6461868. Related paper: Zhang, Qian, Schuller and Wollherr, IEEE TASE, 2020.',
        'source': 'https://zenodo.org/records/6461868', 'license': 'CC BY 4.0', 'robot': 'KUKA LWR4+ 7-axis arm', 'sensor_format': 'External joint torque windows, 7 joints by 1024 samples',
        'preprocessing_module': 'additional_datasets.kuka_collisions', 'sampling_rate': '1 kHz', 'units': 'Nm, as documented by the source.', 'calibration': 'Robot joint torque sensors; calibration details not documented', 'trial_ids': 'None published', 'temporal': 'Fixed 1.024 s windows', 'official_split': 'None',
        'capabilities': {'supervised_classification': S, 'binary_anomaly_detection': N, 'multiclass_failure_diagnosis': S, 'severity_assessment': N, 'temporal_anomaly_detection': N, 'cross_platform_generalisation': N},
        'dictionary': [('cls-joint-1..7.csv', 'Accidental collision windows', 'Input and label'), ('ctc-joint-1..7.csv', 'Intentional contact windows', 'Input and label'), ('fre-joint-1..7.csv', 'Contact-free windows', 'Input and label')],
        'features': 'For each of 7 joints: mean, standard deviation, minimum, maximum, RMS, range, and the standard deviation and peak of the sample-to-sample change. None depend on where the contact occurs in the window.',
        'limitations': ['No session or sequence identifiers exist, so session leakage cannot be ruled out and the score may be optimistic.', 'Windows are pre-segmented around contact events, unlike continuous monitoring.', 'One robot.']},
    'additional_dataset_04': {
        'name': 'AURSAD', 'citation': 'Leporowski, B., Tola, D., Hansen, C., and Iosifidis, A. (2021). AURSAD: Universal Robot Screwdriving Anomaly Detection Dataset. arXiv:2102.01409. Data: https://doi.org/10.5281/zenodo.4559556',
        'source': 'https://doi.org/10.5281/zenodo.4559556', 'license': 'CC BY 4.0', 'robot': 'Universal Robots UR3e with OnRobot Screwdriver', 'sensor_format': '134 robot and screwdriver columns at 100 Hz',
        'preprocessing_module': 'additional_datasets.aursad', 'sampling_rate': '100 Hz', 'units': 'Not stated in the dataset report, so values are treated as source units.', 'calibration': 'Not documented', 'trial_ids': 'sample_nr', 'temporal': 'Time series per sample', 'official_split': 'None',
        'capabilities': {'supervised_classification': S, 'binary_anomaly_detection': S, 'multiclass_failure_diagnosis': S, 'severity_assessment': N, 'temporal_anomaly_detection': N, 'cross_platform_generalisation': N},
        'dictionary': [('actual_current_0..5', 'Joint current', 'Model input'), ('actual_TCP_force_0..5', 'Tool force and torque', 'Model input'), ('actual_qd_0..5', 'Joint velocity', 'Model input'), ('actual_tool_accelerometer_0..2', 'Tool acceleration', 'Model input'), ('output registers', 'Screwdriver outputs', 'Excluded to avoid direct outcome leakage'), ('target_*', 'Commanded values', 'Excluded'), ('joint_temperatures_*, timestamp', 'Session-dependent values', 'Excluded'), ('label', '0 normal, 1 damaged screw, 2 extra component, 3 missing screw, 4 damaged plate thread, 5 loosening', 'Label'), ('sample_nr', 'Recording identifier', 'Group only')],
        'features': 'For each of 21 signals: per-recording mean, standard deviation, minimum, maximum and RMS during tightening.',
        'limitations': ['The source file contains exact duplicate recordings, including pairs with conflicting labels, which were removed.', 'Damaged plate thread has only 3 samples and is not modelled.', 'One robot and one screwdriving setup.']},
    'additional_dataset_05': {
        'name': 'ME-AD', 'citation': 'Giacomuzzo, G., Dalla Libera, A., Arimizu, D., Hachiya, Y., Tsuruta, S., Wakimoto, K., Kuriyama, T., and Romeres, D. (2026). ME-AD: Progressive Robotics Anomaly Detection Dataset. Zenodo. https://doi.org/10.5281/zenodo.20817531',
        'source': 'https://doi.org/10.5281/zenodo.20817531', 'license': 'CC BY-SA 4.0 according to the Zenodo record. The README licence section inside the archive is an unfilled placeholder.', 'robot': 'Mitsubishi Electric RV-7FM-D1-S15 6-axis arm', 'sensor_format': 'Joint position, velocity, acceleration and motor torque per cycle at about 281 Hz',
        'preprocessing_module': 'additional_datasets.me_ad', 'sampling_rate': 'About 281 Hz (0.003555 s)', 'units': 'Documented by the source: rad, rad/s, rad/s2 and Nm.', 'calibration': 'Not documented', 'trial_ids': 'Operation code and cycle order', 'temporal': 'Ordered cycles under progressive degradation', 'official_split': 'Yes: 7 suggested tasks (first 20 cycles train, cycles 21-70 healthy, last 50 faulty)',
        'capabilities': {'supervised_classification': N, 'binary_anomaly_detection': S, 'multiclass_failure_diagnosis': N, 'severity_assessment': N, 'temporal_anomaly_detection': S, 'cross_platform_generalisation': N},
        'dictionary': [('CSV columns 1-6', 'Joint positions (rad)', 'Read for structure only, not a model input'), ('CSV columns 7-12', 'Joint velocities (rad/s)', 'Model input'), ('CSV columns 13-18', 'Joint accelerations (rad/s2)', 'Model input and read-error check'), ('CSV columns 19-24', 'Joint motor torques (Nm)', 'Model input after the source motor direction correction'), ('CSV columns 25-36', 'Model-estimated torques in the source scripts', 'Excluded because the README does not document them'), ('Operation code', 'Motion family, speed and layout', 'Task definition'), ('Cycle order', 'First 70 healthy, last 50 faulty, others unlabelled', 'Label rule from the README')],
        'features': 'For each of 6 joints: torque mean, standard deviation, minimum, maximum and RMS, the mean of torque times velocity sign, and velocity and acceleration RMS.',
        'limitations': ['Healthy cycles always come first and faulty cycles last, so fault effects cannot be fully separated from time drift.', 'Task 1 scores perfectly on joints unrelated to the fault, so its score is not proof of joint 3 fault detection.', 'Detectors failed on operations not seen in training.', 'One robot and one induced fault.', 'Remaining useful life and severity are not supported by the labels.']},
}
