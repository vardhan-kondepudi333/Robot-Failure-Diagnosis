# AURSAD

**Source:** https://doi.org/10.5281/zenodo.4559556

**Citation:** Leporowski, B., Tola, D., Hansen, C., and Iosifidis, A. (2021). AURSAD: Universal Robot Screwdriving Anomaly Detection Dataset. arXiv:2102.01409. Data: https://doi.org/10.5281/zenodo.4559556

**Licence:** CC BY 4.0

**Robot:** Universal Robots UR3e with OnRobot Screwdriver

**Sensors:** 134 robot and screwdriver columns at 100 Hz

## Download information

1 file(s), 6.42 GB, downloaded from the official source and verified using the published MD5 checksum and file size. Original files are kept unchanged in `original/`.

## Pipeline

`python -m additional_datasets.aursad`

## Limitations

- The source file contains exact duplicate recordings, including pairs with conflicting labels, which were removed.
- Damaged plate thread has only 3 samples and is not modelled.
- One robot and one screwdriving setup.
