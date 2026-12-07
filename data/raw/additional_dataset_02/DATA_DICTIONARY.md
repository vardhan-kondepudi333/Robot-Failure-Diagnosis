# Data Dictionary: voraus-AD

| Field | Meaning | Use in this project |
|---|---|---|
| 130 machine signals | Joint, motor, electrical and robot-level signals | Model input |
| sample | Recording identifier | Group only |
| setting | Recording setting | Partition group only |
| anomaly | Anomaly flag | Label |
| category | 12 anomaly types and normal operation | Label |
| time, action, active | Time and program state | Excluded |

**Units:** Published per signal: rad, rad/s, rad/s2, Nm, A, V, W, kg m2.

**Engineered features:** For each of 130 signals: per-sample mean, standard deviation, minimum, maximum and RMS.
