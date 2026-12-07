# Phase 8A Dataset Research

14 candidates were reviewed using official repositories, project pages and original papers. "Not verified" means the fact could not be confirmed from an official source. The complete table is in `reports/phase8a_dataset_comparison.csv`.

## Summary

| ID | Dataset | Robot | Signals | Licence | Priority | Decision | Reason |
|---|---|---|---|---|---|---|---|
| C01 | voraus-AD | Yu-Cobot 6-axis collaborative arm | 130 machine signals: joint position, velocity, torque, motor current, voltage, power | CC BY-NC-SA 4.0 (dataset) | HIGH PRIORITY | SELECTED | Real machine signals, official train and test protocol, and many anomaly types |
| C02 | AURSAD | Universal Robots UR3e with OnRobot Screwdriver | 134 columns including joint currents and TCP force and torque | CC BY 4.0 | HIGH PRIORITY | SELECTED | Directly supports multiclass failure diagnosis with force and torque signals |
| C03 | Robot Joint Torque Measurements for Accidental Collisions and Intentional Contacts | KUKA LWR4+ 7-axis arm | Joint torque on 7 joints (Nm) | CC BY 4.0 | HIGH PRIORITY | SELECTED | Large labelled set from a third robot platform |
| C04 | UR3 CobotOps | Universal Robots UR3 | Joint current, temperature, speed, tool current | CC BY 4.0 | HIGH PRIORITY | SELECTED | Small, open and directly relevant to operational fault detection |
| C05 | ME-AD: Progressive Robotics Anomaly Detection Dataset | Mitsubishi Electric RV-7FM-D1-S15 | Joint position, velocity, acceleration, torque (about 280 Hz) | CC BY-SA 4.0 (Zenodo record) | HIGH PRIORITY | SELECTED | A real progressive actuator fault on a fourth robot manufacturer, processed safely from raw CSV files |
| C06 | Physical Human-Robot Contact Detection | Franka Emika Panda | Motor torque, external torque, joint position and velocity (200 Hz) | Not verified | MEDIUM PRIORITY | MANUAL DOWNLOAD | The repository page returned HTTP 500 during verification, so licence and size could not be confirmed |
| C07 | RoAD: Robotic Arm Dataset | Collaborative arm in a production line | Motion and energy sensors | Not verified | MEDIUM PRIORITY | MANUAL DOWNLOAD | The paper says the data is released, but no official download link could be verified |
| C08 | IMAD-DS (RoboticArm subset) | Scaled wafer-handling arm | Microphone, accelerometer, gyroscope | CC BY-SA 4.0 | MEDIUM PRIORITY | NOT SELECTED | Scaled rig and audio or vibration signals do not match the project sensor focus |
| C09 | REASSEMBLE | Not verified | Force-torque, event cameras, RGB, audio, proprioception | CC BY 4.0 | MEDIUM PRIORITY | NOT SELECTED | A 54.8 GiB archive with no failure categories |
| C10 | Degradation Measurement of Robot Arm Position Accuracy | Universal Robots UR5 | Joint position, velocity, current, torque, temperature; TCP deviation | Public NIST data | LOW PRIORITY | NOT SELECTED | No failure or anomaly labels exist |
| C11 | FAILURE (FINO-Net) | Baxter | RGB, depth, audio | Not verified | LOW PRIORITY | REJECTED | No stated licence, unencrypted IP-address host, and no force or torque data |
| C12 | ALFA | Fixed-wing UAV | Flight telemetry | Not verified | LOW PRIORITY | REJECTED | Different robot domain with no compatible sensors |
| C13 | NIST two-robot workcell process and robot data | Universal Robots UR3 and UR5 | Robot controller and PLC data | NIST open license | NOT SUITABLE | REJECTED | The source reports no known degradations, so no failure labels exist |
| C14 | Motor-Current Dataset for Cycle-Level Payload Estimation on Two KUKA KR3 Robots | Two KUKA KR3 robots | Six-axis motor current | Not verified | NOT SUITABLE | REJECTED | The dataset targets payload estimation rather than failures |

## Selection

5 datasets were selected because they provide real robot signals, failure or anomaly labels, open access and enough documentation. ME-AD also contains pickle files, which are unsafe to load from a downloaded archive, so its pipeline reads only the raw CSV files.

## Candidate details

### C01: voraus-AD

| Field | Value |
|---|---|
| original paper | Brockmann et al., The voraus-AD Dataset for Anomaly Detection in Robot Applications, IEEE Transactions on Robotics, 2023 (arXiv:2311.04765) |
| official source | https://github.com/vorausrobotik/voraus-ad-dataset |
| download link | https://media.vorausrobotik.com/voraus-ad-dataset-100hz.parquet |
| robot platform | Yu-Cobot 6-axis collaborative arm |
| sensor types | 130 machine signals: joint position, velocity, torque, motor current, voltage, power |
| observations | 2,122 pick-and-place samples (948 train normal, 419 test normal, 755 test anomalies) |
| failure categories | 12 anomaly types: axis wear, gripping errors, process errors, collisions |
| normal data | Yes |
| temporal data | Yes, 100 Hz and 500 Hz |
| label quality | High: controlled, documented anomaly types |
| license | CC BY-NC-SA 4.0 (dataset) |
| file format | Parquet |
| relevance | Joint and actuator anomaly detection on a real cobot |
| integration difficulty | Medium |
| priority | HIGH PRIORITY |
| decision | SELECTED |
| decision reason | Real machine signals, official train and test protocol, and many anomaly types |
| authors | Brockmann, Rudolph, Rosenhahn, Wandt |
| publication year | 2023 |
| compressed size | 1.12 GB (Parquet, not an archive) |
| extracted size | Not applicable |
| sampling frequency | 100 Hz file; 500 Hz version also published |
| calibration information | Controller signals; calibration not documented |
| official partitions | Yes: setting 72 trains, others test |
| download status | DOWNLOADED AND VERIFIED |
| final suitability | SUITABLE, INTEGRATED |

### C02: AURSAD

| Field | Value |
|---|---|
| original paper | Leporowski et al., AURSAD: Universal Robot Screwdriving Anomaly Detection Dataset, arXiv:2102.01409 |
| official source | https://doi.org/10.5281/zenodo.4559556 |
| download link | https://zenodo.org/records/4487073/files/AURSAD.h5 |
| robot platform | Universal Robots UR3e with OnRobot Screwdriver |
| sensor types | 134 columns including joint currents and TCP force and torque |
| observations | 2,045 screwdriving samples plus 2,049 loosening samples |
| failure categories | Damaged screw, extra component, missing screw, damaged plate thread |
| normal data | Yes, about 69% |
| temporal data | Yes, 100 Hz |
| label quality | High: per-sample labels |
| license | CC BY 4.0 |
| file format | HDF5 |
| relevance | Force and torque based manipulation failure diagnosis |
| integration difficulty | Medium |
| priority | HIGH PRIORITY |
| decision | SELECTED |
| decision reason | Directly supports multiclass failure diagnosis with force and torque signals |
| authors | Leporowski, Tola, Hansen, Iosifidis |
| publication year | 2021 |
| compressed size | 6.42 GB (HDF5, not an archive) |
| extracted size | Not applicable |
| sampling frequency | 100 Hz |
| calibration information | Not documented |
| official partitions | No |
| download status | DOWNLOADED AND VERIFIED |
| final suitability | SUITABLE AFTER DUPLICATE REMOVAL, INTEGRATED |

### C03: Robot Joint Torque Measurements for Accidental Collisions and Intentional Contacts

| Field | Value |
|---|---|
| original paper | Zhang et al., An online robot collision detection and identification scheme, IEEE TASE, 2020 |
| official source | https://doi.org/10.5281/zenodo.6461868 |
| download link | https://zenodo.org/records/6461868 |
| robot platform | KUKA LWR4+ 7-axis arm |
| sensor types | Joint torque on 7 joints (Nm) |
| observations | 28,641 windows of 1.024 s (6,960 collision, 7,583 contact, 14,098 free) |
| failure categories | Accidental collision, intentional contact |
| normal data | Yes, contact-free windows |
| temporal data | Yes, 1 kHz fixed windows |
| label quality | High for window class; no sequence identifiers |
| license | CC BY 4.0 |
| file format | CSV |
| relevance | Different robot platform and calibrated joint torque |
| integration difficulty | Low |
| priority | HIGH PRIORITY |
| decision | SELECTED |
| decision reason | Large labelled set from a third robot platform |
| authors | Zhang (dataset); Zhang, Qian, Schuller, Wollherr (paper) |
| publication year | 2022 (dataset), 2020 (paper) |
| compressed size | 3.70 GB (22 uncompressed files) |
| extracted size | Not applicable |
| sampling frequency | 1 kHz |
| calibration information | Torque in Nm; sensor calibration not documented |
| official partitions | No |
| download status | DOWNLOADED AND VERIFIED |
| final suitability | SUITABLE WITH LEAKAGE CAVEAT, INTEGRATED |

### C04: UR3 CobotOps

| Field | Value |
|---|---|
| original paper | Tyrovolas et al., Leveraging Information Flow-Based Fuzzy Cognitive Maps for Interpretable Fault Diagnosis in Industrial Robotics, 2024 |
| official source | https://doi.org/10.24432/C5J891 |
| download link | https://archive.ics.uci.edu/dataset/963/ur3+cobotops |
| robot platform | Universal Robots UR3 |
| sensor types | Joint current, temperature, speed, tool current |
| observations | 7,409 rows, 264 cycles |
| failure categories | Grip loss, protective stop |
| normal data | Yes |
| temporal data | Yes, about 1 Hz in one session |
| label quality | Medium: row flags from one session; units undocumented |
| license | CC BY 4.0 |
| file format | XLSX |
| relevance | Operational fault monitoring on a cobot |
| integration difficulty | Low |
| priority | HIGH PRIORITY |
| decision | SELECTED |
| decision reason | Small, open and directly relevant to operational fault detection |
| authors | Tyrovolas, Aliev, Antonelli, Stylios |
| publication year | 2024 |
| compressed size | 1.77 MB (ZIP) |
| extracted size | 1.77 MB (XLSX) |
| sampling frequency | About 1 Hz |
| calibration information | Not documented |
| official partitions | No |
| download status | DOWNLOADED AND VERIFIED |
| final suitability | SUITABLE, INTEGRATED |

### C05: ME-AD: Progressive Robotics Anomaly Detection Dataset

| Field | Value |
|---|---|
| original paper | Not verified |
| official source | https://doi.org/10.5281/zenodo.20817531 |
| download link | https://zenodo.org/records/20817531/files/ME-AD.zip |
| robot platform | Mitsubishi Electric RV-7FM-D1-S15 |
| sensor types | Joint position, velocity, acceleration, torque (about 280 Hz) |
| observations | About 17,000 pick-and-place cycles |
| failure categories | Progressive joint 3 gearbox lubricant fault |
| normal data | Yes |
| temporal data | Yes |
| label quality | High: real progressive hardware fault |
| license | CC BY-SA 4.0 (Zenodo record) |
| file format | ZIP with CSV, pickle and scripts (only CSV files are read) |
| relevance | Highest relevance to actuator degradation |
| integration difficulty | High |
| priority | HIGH PRIORITY |
| decision | SELECTED |
| decision reason | A real progressive actuator fault on a fourth robot manufacturer, processed safely from raw CSV files |
| authors | Giacomuzzo, Dalla Libera, Arimizu, Hachiya, Tsuruta, Wakimoto, Kuriyama, Romeres |
| publication year | 2026 |
| compressed size | 10.79 GB (ZIP) |
| extracted size | 19.31 GB |
| sampling frequency | About 281 Hz |
| calibration information | Torque in Nm; calibration not documented |
| official partitions | Suggested tasks in README |
| download status | DOWNLOADED, VERIFIED, CRC TESTED |
| final suitability | SUITABLE IN DISTRIBUTION ONLY, INTEGRATED |

### C06: Physical Human-Robot Contact Detection

| Field | Value |
|---|---|
| original paper | Not verified |
| official source | https://doi.org/10.17632/ctw2256phb.2 |
| download link | https://data.mendeley.com/datasets/ctw2256phb/2 |
| robot platform | Franka Emika Panda |
| sensor types | Motor torque, external torque, joint position and velocity (200 Hz) |
| observations | Not verified |
| failure categories | Collision and intentional contact by link |
| normal data | Not verified |
| temporal data | Yes, 140 ms samples |
| label quality | Not verified |
| license | Not verified |
| file format | Not verified |
| relevance | Contact diagnosis on another robot |
| integration difficulty | Medium |
| priority | MEDIUM PRIORITY |
| decision | MANUAL DOWNLOAD |
| decision reason | The repository page returned HTTP 500 during verification, so licence and size could not be confirmed |
| authors | Not verified |
| publication year | Not verified |
| compressed size | Not verified |
| extracted size | Not verified |
| sampling frequency | 200 Hz |
| calibration information | Not verified |
| official partitions | Not verified |
| download status | MANUAL DOWNLOAD REQUIRED |
| final suitability | POTENTIALLY SUITABLE, BLOCKED |

### C07: RoAD: Robotic Arm Dataset

| Field | Value |
|---|---|
| original paper | Mascolini et al., IECON 2023 |
| official source | https://iris.polito.it/handle/11583/2982400 |
| download link | Not verified |
| robot platform | Collaborative arm in a production line |
| sensor types | Motion and energy sensors |
| observations | Not verified |
| failure categories | Annotated anomaly scenarios |
| normal data | Yes |
| temporal data | Yes |
| label quality | Not verified |
| license | Not verified |
| file format | Not verified |
| relevance | Multivariate time series anomaly detection |
| integration difficulty | Unknown |
| priority | MEDIUM PRIORITY |
| decision | MANUAL DOWNLOAD |
| decision reason | The paper says the data is released, but no official download link could be verified |
| authors | Mascolini, Ponzio, Macii, Vinco, Di Cataldo, Fummi |
| publication year | 2023 |
| compressed size | Not verified |
| extracted size | Not verified |
| sampling frequency | Not verified |
| calibration information | Not verified |
| official partitions | Not verified |
| download status | MANUAL DOWNLOAD REQUIRED |
| final suitability | POTENTIALLY SUITABLE, BLOCKED |

### C08: IMAD-DS (RoboticArm subset)

| Field | Value |
|---|---|
| original paper | Not verified |
| official source | https://doi.org/10.5281/zenodo.12665499 |
| download link | https://zenodo.org/records/12665499/files/RoboticArm.7z |
| robot platform | Scaled wafer-handling arm |
| sensor types | Microphone, accelerometer, gyroscope |
| observations | Not verified |
| failure categories | Removed bolts causing imbalance |
| normal data | Yes |
| temporal data | Yes, up to 16 kHz |
| label quality | Not verified |
| license | CC BY-SA 4.0 |
| file format | 7z with Parquet |
| relevance | Domain shift, but a scaled test rig with external vibration sensors |
| integration difficulty | High |
| priority | MEDIUM PRIORITY |
| decision | NOT SELECTED |
| decision reason | Scaled rig and audio or vibration signals do not match the project sensor focus |
| authors | Augusti, Albertini, Sannino, Esmer, Bernardini |
| publication year | 2024 |
| compressed size | 3.55 GB (RoboticArm.7z) |
| extracted size | Not verified |
| sampling frequency | Microphone 16 kHz; accelerometer and gyroscope 6.7 kHz |
| calibration information | Not verified |
| official partitions | Yes: source and target train and test folders |
| download status | NOT DOWNLOADED |
| final suitability | NOT SELECTED |

### C09: REASSEMBLE

| Field | Value |
|---|---|
| original paper | REASSEMBLE: A Multimodal Dataset for Contact-rich Robotic Assembly and Disassembly, RSS 2025 (arXiv:2502.05086) |
| official source | https://doi.org/10.48436/0ewrv-8cb44 |
| download link | https://researchdata.tuwien.ac.at/records/0ewrv-8cb44 |
| robot platform | Not verified |
| sensor types | Force-torque, event cameras, RGB, audio, proprioception |
| observations | 4,551 demonstrations, 4,035 successful |
| failure categories | Boolean action success only |
| normal data | Yes |
| temporal data | Yes |
| label quality | Medium: success flag without failure types |
| license | CC BY 4.0 |
| file format | HDF5 |
| relevance | Force and torque manipulation outcome |
| integration difficulty | High |
| priority | MEDIUM PRIORITY |
| decision | NOT SELECTED |
| decision reason | A 54.8 GiB archive with no failure categories |
| authors | Not verified |
| publication year | 2025 |
| compressed size | 54.8 GiB (data.zip) |
| extracted size | Not verified |
| sampling frequency | Not verified |
| calibration information | Not verified |
| official partitions | Split file published |
| download status | NOT DOWNLOADED |
| final suitability | NOT SELECTED |

### C10: Degradation Measurement of Robot Arm Position Accuracy

| Field | Value |
|---|---|
| original paper | Qiao and Weiss, Journal of Manufacturing Systems, 2018 |
| official source | https://doi.org/10.18434/M31962 |
| download link | https://www.nist.gov/el/intelligent-systems-division-73500/degradation-measurement-robot-arm-position-accuracy |
| robot platform | Universal Robots UR5 |
| sensor types | Joint position, velocity, current, torque, temperature; TCP deviation |
| observations | 18 test runs |
| failure categories | None labelled |
| normal data | Not applicable |
| temporal data | Yes, 125 Hz |
| label quality | No fault labels |
| license | Public NIST data |
| file format | CSV, XLSX |
| relevance | Accuracy degradation, not fault diagnosis |
| integration difficulty | Medium |
| priority | LOW PRIORITY |
| decision | NOT SELECTED |
| decision reason | No failure or anomaly labels exist |
| authors | Qiao, Weiss |
| publication year | 2018 |
| compressed size | Not verified |
| extracted size | Not verified |
| sampling frequency | 125 Hz |
| calibration information | Not verified |
| official partitions | No |
| download status | NOT DOWNLOADED |
| final suitability | NOT SUITABLE FOR FAILURE LABELS |

### C11: FAILURE (FINO-Net)

| Field | Value |
|---|---|
| original paper | Inceoglu et al., FINO-Net, IROS 2021 (arXiv:2011.05817) |
| official source | https://air.cs.itu.edu.tr/projects/finonet.html |
| download link | http://160.75.159.4/data/failure.zip |
| robot platform | Baxter |
| sensor types | RGB, depth, audio |
| observations | 229 recordings plus 99 extension recordings |
| failure categories | Manipulation failure types |
| normal data | Yes |
| temporal data | Yes |
| label quality | Medium |
| license | Not verified |
| file format | ZIP |
| relevance | Manipulation failures without force or torque signals |
| integration difficulty | High |
| priority | LOW PRIORITY |
| decision | REJECTED |
| decision reason | No stated licence, unencrypted IP-address host, and no force or torque data |
| authors | Inceoglu et al. |
| publication year | 2021 |
| compressed size | About 9.5 GB |
| extracted size | About 20 GB |
| sampling frequency | Not verified |
| calibration information | Not verified |
| official partitions | Not verified |
| download status | NOT DOWNLOADED |
| final suitability | REJECTED |

### C12: ALFA

| Field | Value |
|---|---|
| original paper | Keipour et al., ALFA: A Dataset for UAV Fault and Anomaly Detection, IJRR 2021 |
| official source | https://doi.org/10.1184/R1/12707963 |
| download link | https://doi.org/10.1184/R1/12707963 |
| robot platform | Fixed-wing UAV |
| sensor types | Flight telemetry |
| observations | 47 flights, about 66 minutes |
| failure categories | Engine and control-surface faults |
| normal data | Yes |
| temporal data | Yes |
| label quality | High |
| license | Not verified |
| file format | Not verified |
| relevance | Fault detection, but on aircraft rather than robot arms |
| integration difficulty | High |
| priority | LOW PRIORITY |
| decision | REJECTED |
| decision reason | Different robot domain with no compatible sensors |
| authors | Keipour, Mousaei, Scherer |
| publication year | 2021 |
| compressed size | Not verified |
| extracted size | Not verified |
| sampling frequency | Not verified |
| calibration information | Not verified |
| official partitions | Not verified |
| download status | NOT DOWNLOADED |
| final suitability | REJECTED |

### C13: NIST two-robot workcell process and robot data

| Field | Value |
|---|---|
| original paper | Not verified |
| official source | https://doi.org/10.18434/mds2-2361 |
| download link | https://data.nist.gov/od/id/mds2-2361 |
| robot platform | Universal Robots UR3 and UR5 |
| sensor types | Robot controller and PLC data |
| observations | Not verified |
| failure categories | None: nominal operation only |
| normal data | Yes |
| temporal data | Yes |
| label quality | No fault labels |
| license | NIST open license |
| file format | ZIP |
| relevance | Nominal baseline only |
| integration difficulty | Medium |
| priority | NOT SUITABLE |
| decision | REJECTED |
| decision reason | The source reports no known degradations, so no failure labels exist |
| authors | Not verified |
| publication year | Not verified |
| compressed size | Not verified |
| extracted size | Not verified |
| sampling frequency | Not verified |
| calibration information | Not verified |
| official partitions | No |
| download status | NOT DOWNLOADED |
| final suitability | REJECTED |

### C14: Motor-Current Dataset for Cycle-Level Payload Estimation on Two KUKA KR3 Robots

| Field | Value |
|---|---|
| original paper | Not verified |
| official source | https://zenodo.org/records/21456277 |
| download link | https://zenodo.org/records/21456277 |
| robot platform | Two KUKA KR3 robots |
| sensor types | Six-axis motor current |
| observations | Not verified |
| failure categories | None: payload estimation |
| normal data | Not verified |
| temporal data | Yes |
| label quality | Payload targets, not faults |
| license | Not verified |
| file format | Not verified |
| relevance | Built for payload estimation |
| integration difficulty | Medium |
| priority | NOT SUITABLE |
| decision | REJECTED |
| decision reason | The dataset targets payload estimation rather than failures |
| authors | Not verified |
| publication year | Not verified |
| compressed size | Not verified |
| extracted size | Not verified |
| sampling frequency | Not verified |
| calibration information | Not verified |
| official partitions | Not verified |
| download status | NOT DOWNLOADED |
| final suitability | REJECTED |
