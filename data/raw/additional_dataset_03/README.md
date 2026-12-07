# KUKA LWR4+ Joint Torque Collisions

**Source:** https://zenodo.org/records/6461868

**Citation:** Zhang, Z. (2022). The Robot Joint Torque Measurements for Accidental Collisions and Intentional Contacts. Zenodo. https://doi.org/10.5281/zenodo.6461868. Related paper: Zhang, Qian, Schuller and Wollherr, IEEE TASE, 2020.

**Licence:** CC BY 4.0

**Robot:** KUKA LWR4+ 7-axis arm

**Sensors:** External joint torque windows, 7 joints by 1024 samples

## Download information

22 file(s), 3.69 GB, downloaded from the official source and verified using the published MD5 checksum and file size. Original files are kept unchanged in `original/`.

## Pipeline

`python -m additional_datasets.kuka_collisions`

## Limitations

- No session or sequence identifiers exist, so session leakage cannot be ruled out and the score may be optimistic.
- Windows are pre-segmented around contact events, unlike continuous monitoring.
- One robot.
