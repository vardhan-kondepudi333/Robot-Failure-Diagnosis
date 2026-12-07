# Integrity Report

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

## Files

| File | Bytes | SHA-256 | Published MD5 verified |
|---|---|---|---|
| cls-joint-1.csv | 128041914 | 67138349e724de6b45129e7bc1ac631339d5b792ec666e085d8060b8936bf6fd | True |
| cls-joint-2.csv | 126526851 | 51522748b4952ba042d8449ae6c464836c974b5a750a4c6289ac6892f36f0292 | True |
| cls-joint-3.csv | 127912669 | c81fe61bc1033a180b37b42f58d01dee31a1b6530e8e7011442cd9ddffb61b3a | True |
| cls-joint-4.csv | 128588564 | 80881d07469b65813e83d8851ac541efe04c5fa910b3aa22b53905f0295f1d61 | True |
| cls-joint-5.csv | 129796648 | 1ba95ce530be22af09dfcbbcdd262f6b816659018fc257511c91e18e32b04eee | True |
| cls-joint-6.csv | 128250543 | 50cf2e8d8c540ddab1ad06114b5fd1e42acffc3a9aad6276cac852ba1114cd2e | True |
| cls-joint-7.csv | 129572496 | adfcbacef9e44ea3c0f79cb7a4770f8fe0cb49d343b9c2ff432a340dfc87c5e9 | True |
| ctc-joint-1.csv | 137105202 | ac3de502877c6c35ae833f817350e3cc5ec6c7bc4ca8302addf621ed7b82ccfd | True |
| ctc-joint-2.csv | 135230652 | 7476bdfe89043ac4e150cf50565a536d6304c96d2cb44526a0986da5e5c91267 | True |
| ctc-joint-3.csv | 137127545 | 7295a70b1ae20f9d44d9aaea72c594e2c67c55fbea09208049d9b3212a227a76 | True |
| ctc-joint-4.csv | 137042156 | e2301397bcfe2a4d933356b421cd93ffda08d7d51370c59f75c520bb17972465 | True |
| ctc-joint-5.csv | 139676793 | 59a4d5f27ae3d75fc59e6aaddf0c2f26165814825f42f37da9fcbdbf0306a34e | True |
| ctc-joint-6.csv | 137970835 | fa7a3ef6b75f8c18bee51c2cf1d1a572e2919aec7a33b2d6ab51ee54adb86457 | True |
| ctc-joint-7.csv | 140449887 | e26a17abf4e077072c36e0a8aa3dc50cf918f4c856c4f2dd02d7243e6f4c2dca | True |
| fre-joint-1.csv | 260695040 | 5978ddb26f6f947539d5ba6481da66c4a755265f1038bc4f243c9c1e0c6f1424 | True |
| fre-joint-2.csv | 256618433 | 04458fa63040f379b2a473b49ae1de5e46ba4df6a6cd1be1b829d84b451aeda1 | True |
| fre-joint-3.csv | 258733365 | d71f0ecfddf460c45b13495eb26b92430fba8daae8eea6b87f0fcc58ca873086 | True |
| fre-joint-4.csv | 260786304 | cc57c29d2d8cc4b8646e323dc1302c410c73f09771f0de992e156197087a8533 | True |
| fre-joint-5.csv | 263386710 | bfa77265a37da3173b2ccf669db90314c0d437493b3cd36a1fa757bdba53bd14 | True |
| fre-joint-6.csv | 260082453 | 7c8a44aaaf365549db2a6f9379d770ca06311193412a3947cb9b2a1713994eb8 | True |
| fre-joint-7.csv | 262074614 | 04cf3abda4f3ddc7ddc4be7fa7fe9c8d4d3d93d79116b04834890d464b5565e2 | True |
| ReadMe.md | 1539 | 6d382b37dffb1e4038c017242b566819ae8db665599f73964b04eb77f664fae5 | True |
