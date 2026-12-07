# voraus-AD

**Source:** https://github.com/vorausrobotik/voraus-ad-dataset

**Citation:** Brockmann, J. T., Rudolph, M., Rosenhahn, B., and Wandt, B. (2023). The voraus-AD Dataset for Anomaly Detection in Robot Applications. IEEE Transactions on Robotics.

**Licence:** CC BY-NC-SA 4.0 (non-commercial use only)

**Robot:** Yu-Cobot 6-axis collaborative arm

**Sensors:** 130 machine signals per time step at 100 Hz

## Download information

1 file(s), 1.12 GB, downloaded from the official source and verified using the file size where published, plus a recorded SHA-256 hash. Original files are kept unchanged in `original/`.

## Pipeline

`python -m additional_datasets.voraus_ad`

## Limitations

- One robot and one pick-and-place program.
- Results drop sharply when recording settings are unseen, so session effects strongly influence diagnosis.
- Three anomaly types were recorded under one setting each and cannot be tested on unseen settings.
- The licence does not allow commercial use.
