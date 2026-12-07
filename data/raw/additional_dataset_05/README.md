# ME-AD

**Source:** https://doi.org/10.5281/zenodo.20817531

**Citation:** Giacomuzzo, G., Dalla Libera, A., Arimizu, D., Hachiya, Y., Tsuruta, S., Wakimoto, K., Kuriyama, T., and Romeres, D. (2026). ME-AD: Progressive Robotics Anomaly Detection Dataset. Zenodo. https://doi.org/10.5281/zenodo.20817531

**Licence:** CC BY-SA 4.0 according to the Zenodo record. The README licence section inside the archive is an unfilled placeholder.

**Robot:** Mitsubishi Electric RV-7FM-D1-S15 6-axis arm

**Sensors:** Joint position, velocity, acceleration and motor torque per cycle at about 281 Hz

## Download information

1 file(s), 10.79 GB, downloaded from the official source and verified using the published MD5 checksum and file size. Original files are kept unchanged in `original/`.

## Pipeline

`python -m additional_datasets.me_ad`

## Limitations

- Healthy cycles always come first and faulty cycles last, so fault effects cannot be fully separated from time drift.
- Task 1 scores perfectly on joints unrelated to the fault, so its score is not proof of joint 3 fault detection.
- Detectors failed on operations not seen in training.
- One robot and one induced fault.
- Remaining useful life and severity are not supported by the labels.
