"""Candidate datasets reviewed in Phase 8A. 'Not verified' means the fact could not be confirmed from an official source."""
from __future__ import annotations

NV = 'Not verified'
EXTRA_COLUMNS = ['authors', 'publication_year', 'compressed_size', 'extracted_size', 'sampling_frequency', 'calibration_information', 'official_partitions', 'download_status', 'final_suitability']
EXTRA = {
    'C01': ['Brockmann, Rudolph, Rosenhahn, Wandt', '2023', '1.12 GB (Parquet, not an archive)', 'Not applicable', '100 Hz file; 500 Hz version also published', 'Controller signals; calibration not documented', 'Yes: setting 72 trains, others test', 'DOWNLOADED AND VERIFIED', 'SUITABLE, INTEGRATED'],
    'C02': ['Leporowski, Tola, Hansen, Iosifidis', '2021', '6.42 GB (HDF5, not an archive)', 'Not applicable', '100 Hz', 'Not documented', 'No', 'DOWNLOADED AND VERIFIED', 'SUITABLE AFTER DUPLICATE REMOVAL, INTEGRATED'],
    'C03': ['Zhang (dataset); Zhang, Qian, Schuller, Wollherr (paper)', '2022 (dataset), 2020 (paper)', '3.70 GB (22 uncompressed files)', 'Not applicable', '1 kHz', 'Torque in Nm; sensor calibration not documented', 'No', 'DOWNLOADED AND VERIFIED', 'SUITABLE WITH LEAKAGE CAVEAT, INTEGRATED'],
    'C04': ['Tyrovolas, Aliev, Antonelli, Stylios', '2024', '1.77 MB (ZIP)', '1.77 MB (XLSX)', 'About 1 Hz', 'Not documented', 'No', 'DOWNLOADED AND VERIFIED', 'SUITABLE, INTEGRATED'],
    'C05': ['Giacomuzzo, Dalla Libera, Arimizu, Hachiya, Tsuruta, Wakimoto, Kuriyama, Romeres', '2026', '10.79 GB (ZIP)', '19.31 GB', 'About 281 Hz', 'Torque in Nm; calibration not documented', 'Suggested tasks in README', 'DOWNLOADED, VERIFIED, CRC TESTED', 'SUITABLE IN DISTRIBUTION ONLY, INTEGRATED'],
    'C06': [NV, NV, NV, NV, '200 Hz', NV, NV, 'MANUAL DOWNLOAD REQUIRED', 'POTENTIALLY SUITABLE, BLOCKED'],
    'C07': ['Mascolini, Ponzio, Macii, Vinco, Di Cataldo, Fummi', '2023', NV, NV, NV, NV, NV, 'MANUAL DOWNLOAD REQUIRED', 'POTENTIALLY SUITABLE, BLOCKED'],
    'C08': ['Augusti, Albertini, Sannino, Esmer, Bernardini', '2024', '3.55 GB (RoboticArm.7z)', NV, 'Microphone 16 kHz; accelerometer and gyroscope 6.7 kHz', NV, 'Yes: source and target train and test folders', 'NOT DOWNLOADED', 'NOT SELECTED'],
    'C09': [NV, '2025', '54.8 GiB (data.zip)', NV, NV, NV, 'Split file published', 'NOT DOWNLOADED', 'NOT SELECTED'],
    'C10': ['Qiao, Weiss', '2018', NV, NV, '125 Hz', NV, 'No', 'NOT DOWNLOADED', 'NOT SUITABLE FOR FAILURE LABELS'],
    'C11': ['Inceoglu et al.', '2021', 'About 9.5 GB', 'About 20 GB', NV, NV, NV, 'NOT DOWNLOADED', 'REJECTED'],
    'C12': ['Keipour, Mousaei, Scherer', '2021', NV, NV, NV, NV, NV, 'NOT DOWNLOADED', 'REJECTED'],
    'C13': [NV, NV, NV, NV, NV, NV, 'No', 'NOT DOWNLOADED', 'REJECTED'],
    'C14': [NV, NV, NV, NV, NV, NV, NV, 'NOT DOWNLOADED', 'REJECTED'],
}
COLUMNS = ['candidate', 'dataset_name', 'original_paper', 'official_source', 'download_link', 'robot_platform', 'sensor_types', 'observations', 'failure_categories', 'normal_data', 'temporal_data',
           'label_quality', 'license', 'file_format', 'relevance', 'integration_difficulty', 'priority', 'decision', 'decision_reason']

CANDIDATES = [
    ['C01', 'voraus-AD', 'Brockmann et al., The voraus-AD Dataset for Anomaly Detection in Robot Applications, IEEE Transactions on Robotics, 2023 (arXiv:2311.04765)', 'https://github.com/vorausrobotik/voraus-ad-dataset', 'https://media.vorausrobotik.com/voraus-ad-dataset-100hz.parquet',
     'Yu-Cobot 6-axis collaborative arm', '130 machine signals: joint position, velocity, torque, motor current, voltage, power', '2,122 pick-and-place samples (948 train normal, 419 test normal, 755 test anomalies)', '12 anomaly types: axis wear, gripping errors, process errors, collisions', 'Yes', 'Yes, 100 Hz and 500 Hz', 'High: controlled, documented anomaly types',
     'CC BY-NC-SA 4.0 (dataset)', 'Parquet', 'Joint and actuator anomaly detection on a real cobot', 'Medium', 'HIGH PRIORITY', 'SELECTED', 'Real machine signals, official train and test protocol, and many anomaly types'],
    ['C02', 'AURSAD', 'Leporowski et al., AURSAD: Universal Robot Screwdriving Anomaly Detection Dataset, arXiv:2102.01409', 'https://doi.org/10.5281/zenodo.4559556', 'https://zenodo.org/records/4487073/files/AURSAD.h5',
     'Universal Robots UR3e with OnRobot Screwdriver', '134 columns including joint currents and TCP force and torque', '2,045 screwdriving samples plus 2,049 loosening samples', 'Damaged screw, extra component, missing screw, damaged plate thread', 'Yes, about 69%', 'Yes, 100 Hz', 'High: per-sample labels',
     'CC BY 4.0', 'HDF5', 'Force and torque based manipulation failure diagnosis', 'Medium', 'HIGH PRIORITY', 'SELECTED', 'Directly supports multiclass failure diagnosis with force and torque signals'],
    ['C03', 'Robot Joint Torque Measurements for Accidental Collisions and Intentional Contacts', 'Zhang et al., An online robot collision detection and identification scheme, IEEE TASE, 2020', 'https://doi.org/10.5281/zenodo.6461868', 'https://zenodo.org/records/6461868',
     'KUKA LWR4+ 7-axis arm', 'Joint torque on 7 joints (Nm)', '28,641 windows of 1.024 s (6,960 collision, 7,583 contact, 14,098 free)', 'Accidental collision, intentional contact', 'Yes, contact-free windows', 'Yes, 1 kHz fixed windows', 'High for window class; no sequence identifiers',
     'CC BY 4.0', 'CSV', 'Different robot platform and calibrated joint torque', 'Low', 'HIGH PRIORITY', 'SELECTED', 'Large labelled set from a third robot platform'],
    ['C04', 'UR3 CobotOps', 'Tyrovolas et al., Leveraging Information Flow-Based Fuzzy Cognitive Maps for Interpretable Fault Diagnosis in Industrial Robotics, 2024', 'https://doi.org/10.24432/C5J891', 'https://archive.ics.uci.edu/dataset/963/ur3+cobotops',
     'Universal Robots UR3', 'Joint current, temperature, speed, tool current', '7,409 rows, 264 cycles', 'Grip loss, protective stop', 'Yes', 'Yes, about 1 Hz in one session', 'Medium: row flags from one session; units undocumented',
     'CC BY 4.0', 'XLSX', 'Operational fault monitoring on a cobot', 'Low', 'HIGH PRIORITY', 'SELECTED', 'Small, open and directly relevant to operational fault detection'],
    ['C05', 'ME-AD: Progressive Robotics Anomaly Detection Dataset', NV, 'https://doi.org/10.5281/zenodo.20817531', 'https://zenodo.org/records/20817531/files/ME-AD.zip',
     'Mitsubishi Electric RV-7FM-D1-S15', 'Joint position, velocity, acceleration, torque (about 280 Hz)', 'About 17,000 pick-and-place cycles', 'Progressive joint 3 gearbox lubricant fault', 'Yes', 'Yes', 'High: real progressive hardware fault',
     'CC BY-SA 4.0 (Zenodo record)', 'ZIP with CSV, pickle and scripts (only CSV files are read)', 'Highest relevance to actuator degradation', 'High', 'HIGH PRIORITY', 'SELECTED', 'A real progressive actuator fault on a fourth robot manufacturer, processed safely from raw CSV files'],
    ['C06', 'Physical Human-Robot Contact Detection', NV, 'https://doi.org/10.17632/ctw2256phb.2', 'https://data.mendeley.com/datasets/ctw2256phb/2',
     'Franka Emika Panda', 'Motor torque, external torque, joint position and velocity (200 Hz)', NV, 'Collision and intentional contact by link', NV, 'Yes, 140 ms samples', NV, NV, NV, 'Contact diagnosis on another robot', 'Medium', 'MEDIUM PRIORITY', 'MANUAL DOWNLOAD', 'The repository page returned HTTP 500 during verification, so licence and size could not be confirmed'],
    ['C07', 'RoAD: Robotic Arm Dataset', 'Mascolini et al., IECON 2023', 'https://iris.polito.it/handle/11583/2982400', NV,
     'Collaborative arm in a production line', 'Motion and energy sensors', NV, 'Annotated anomaly scenarios', 'Yes', 'Yes', NV, NV, NV, 'Multivariate time series anomaly detection', 'Unknown', 'MEDIUM PRIORITY', 'MANUAL DOWNLOAD', 'The paper says the data is released, but no official download link could be verified'],
    ['C08', 'IMAD-DS (RoboticArm subset)', NV, 'https://doi.org/10.5281/zenodo.12665499', 'https://zenodo.org/records/12665499/files/RoboticArm.7z',
     'Scaled wafer-handling arm', 'Microphone, accelerometer, gyroscope', NV, 'Removed bolts causing imbalance', 'Yes', 'Yes, up to 16 kHz', NV, 'CC BY-SA 4.0', '7z with Parquet', 'Domain shift, but a scaled test rig with external vibration sensors', 'High', 'MEDIUM PRIORITY', 'NOT SELECTED', 'Scaled rig and audio or vibration signals do not match the project sensor focus'],
    ['C09', 'REASSEMBLE', 'REASSEMBLE: A Multimodal Dataset for Contact-rich Robotic Assembly and Disassembly, RSS 2025 (arXiv:2502.05086)', 'https://doi.org/10.48436/0ewrv-8cb44', 'https://researchdata.tuwien.ac.at/records/0ewrv-8cb44',
     NV, 'Force-torque, event cameras, RGB, audio, proprioception', '4,551 demonstrations, 4,035 successful', 'Boolean action success only', 'Yes', 'Yes', 'Medium: success flag without failure types', 'CC BY 4.0', 'HDF5', 'Force and torque manipulation outcome', 'High', 'MEDIUM PRIORITY', 'NOT SELECTED', 'A 54.8 GiB archive with no failure categories'],
    ['C10', 'Degradation Measurement of Robot Arm Position Accuracy', 'Qiao and Weiss, Journal of Manufacturing Systems, 2018', 'https://doi.org/10.18434/M31962', 'https://www.nist.gov/el/intelligent-systems-division-73500/degradation-measurement-robot-arm-position-accuracy',
     'Universal Robots UR5', 'Joint position, velocity, current, torque, temperature; TCP deviation', '18 test runs', 'None labelled', 'Not applicable', 'Yes, 125 Hz', 'No fault labels', 'Public NIST data', 'CSV, XLSX', 'Accuracy degradation, not fault diagnosis', 'Medium', 'LOW PRIORITY', 'NOT SELECTED', 'No failure or anomaly labels exist'],
    ['C11', 'FAILURE (FINO-Net)', 'Inceoglu et al., FINO-Net, IROS 2021 (arXiv:2011.05817)', 'https://air.cs.itu.edu.tr/projects/finonet.html', 'http://160.75.159.4/data/failure.zip',
     'Baxter', 'RGB, depth, audio', '229 recordings plus 99 extension recordings', 'Manipulation failure types', 'Yes', 'Yes', 'Medium', NV, 'ZIP', 'Manipulation failures without force or torque signals', 'High', 'LOW PRIORITY', 'REJECTED', 'No stated licence, unencrypted IP-address host, and no force or torque data'],
    ['C12', 'ALFA', 'Keipour et al., ALFA: A Dataset for UAV Fault and Anomaly Detection, IJRR 2021', 'https://doi.org/10.1184/R1/12707963', 'https://doi.org/10.1184/R1/12707963',
     'Fixed-wing UAV', 'Flight telemetry', '47 flights, about 66 minutes', 'Engine and control-surface faults', 'Yes', 'Yes', 'High', NV, NV, 'Fault detection, but on aircraft rather than robot arms', 'High', 'LOW PRIORITY', 'REJECTED', 'Different robot domain with no compatible sensors'],
    ['C13', 'NIST two-robot workcell process and robot data', NV, 'https://doi.org/10.18434/mds2-2361', 'https://data.nist.gov/od/id/mds2-2361',
     'Universal Robots UR3 and UR5', 'Robot controller and PLC data', NV, 'None: nominal operation only', 'Yes', 'Yes', 'No fault labels', 'NIST open license', 'ZIP', 'Nominal baseline only', 'Medium', 'NOT SUITABLE', 'REJECTED', 'The source reports no known degradations, so no failure labels exist'],
    ['C14', 'Motor-Current Dataset for Cycle-Level Payload Estimation on Two KUKA KR3 Robots', NV, 'https://zenodo.org/records/21456277', 'https://zenodo.org/records/21456277',
     'Two KUKA KR3 robots', 'Six-axis motor current', NV, 'None: payload estimation', NV, 'Yes', 'Payload targets, not faults', NV, NV, 'Built for payload estimation', 'Medium', 'NOT SUITABLE', 'REJECTED', 'The dataset targets payload estimation rather than failures'],
]


def full_catalog():
    """Return the catalogue with every documented field."""
    import pandas as pd
    frame = pd.DataFrame(CANDIDATES, columns=COLUMNS)
    extra = pd.DataFrame([[k] + v for k, v in EXTRA.items()], columns=['candidate'] + EXTRA_COLUMNS)
    return frame.merge(extra, on='candidate', how='left', validate='one_to_one')
