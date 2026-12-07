# Data Dictionary: KUKA LWR4+ Joint Torque Collisions

| Field | Meaning | Use in this project |
|---|---|---|
| cls-joint-1..7.csv | Accidental collision windows | Input and label |
| ctc-joint-1..7.csv | Intentional contact windows | Input and label |
| fre-joint-1..7.csv | Contact-free windows | Input and label |

**Units:** Nm, as documented by the source.

**Engineered features:** For each of 7 joints: mean, standard deviation, minimum, maximum, RMS, range, and the standard deviation and peak of the sample-to-sample change. None depend on where the contact occurs in the window.
