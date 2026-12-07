# Data Dictionary: UR3 CobotOps

| Field | Meaning | Use in this project |
|---|---|---|
| Current_J0..J5 | Joint current | Model input |
| Speed_J0..J5 | Joint speed | Model input |
| Tool_current | Tool current | Model input |
| Temperature_T0, Temperature_J1..J5 | Joint temperature | Excluded because it tracks elapsed session time |
| cycle | Operation cycle | Partition group only |
| Num, Timestamp | Row order and time | Ordering only |
| grip_lost | Grip loss flag | Label |
| Robot_ProtectiveStop | Protective stop flag | Label |

**Units:** Units are not documented by the source, so values are treated as source units.

**Engineered features:** For each of 13 signals: the current value, plus the mean and standard deviation of the current and previous 9 rows.
