# Data Dictionary: ME-AD

| Field | Meaning | Use in this project |
|---|---|---|
| CSV columns 1-6 | Joint positions (rad) | Read for structure only, not a model input |
| CSV columns 7-12 | Joint velocities (rad/s) | Model input |
| CSV columns 13-18 | Joint accelerations (rad/s2) | Model input and read-error check |
| CSV columns 19-24 | Joint motor torques (Nm) | Model input after the source motor direction correction |
| CSV columns 25-36 | Model-estimated torques in the source scripts | Excluded because the README does not document them |
| Operation code | Motion family, speed and layout | Task definition |
| Cycle order | First 70 healthy, last 50 faulty, others unlabelled | Label rule from the README |

**Units:** Documented by the source: rad, rad/s, rad/s2 and Nm.

**Engineered features:** For each of 6 joints: torque mean, standard deviation, minimum, maximum and RMS, the mean of torque times velocity sign, and velocity and acceleration RMS.
