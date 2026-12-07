# Data Dictionary: AURSAD

| Field | Meaning | Use in this project |
|---|---|---|
| actual_current_0..5 | Joint current | Model input |
| actual_TCP_force_0..5 | Tool force and torque | Model input |
| actual_qd_0..5 | Joint velocity | Model input |
| actual_tool_accelerometer_0..2 | Tool acceleration | Model input |
| output registers | Screwdriver outputs | Excluded to avoid direct outcome leakage |
| target_* | Commanded values | Excluded |
| joint_temperatures_*, timestamp | Session-dependent values | Excluded |
| label | 0 normal, 1 damaged screw, 2 extra component, 3 missing screw, 4 damaged plate thread, 5 loosening | Label |
| sample_nr | Recording identifier | Group only |

**Units:** Not stated in the dataset report, so values are treated as source units.

**Engineered features:** For each of 21 signals: per-recording mean, standard deviation, minimum, maximum and RMS during tightening.
