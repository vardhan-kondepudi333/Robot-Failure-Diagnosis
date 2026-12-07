# UR3 CobotOps

**Source:** https://archive.ics.uci.edu/dataset/963/ur3+cobotops

**Citation:** Tyrovolas, M., Aliev, K., Antonelli, D., and Stylios, C. (2024). UR3 CobotOps [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5J891

**Licence:** CC BY 4.0

**Robot:** Universal Robots UR3

**Sensors:** Joint current, joint speed, tool current and joint temperature rows at about 1 Hz

## Download information

1 file(s), 0.00 GB, downloaded from the official source and verified using the file size where published, plus a recorded SHA-256 hash. Original files are kept unchanged in `original/`.

## Pipeline

`python -m additional_datasets.ur3_cobotops`

## Limitations

- One robot and one session.
- Labels are concurrent state flags, so the models detect events and do not predict them.
- Sensor units are undocumented.
