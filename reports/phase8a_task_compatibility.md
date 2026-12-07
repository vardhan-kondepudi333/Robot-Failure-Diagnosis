# Phase 8A Task Compatibility

Each cell is based on the labels and structure actually present in the data. "SUPPORTED" means an experiment was run; it does not mean the result is strong.

| Dataset | Binary classification | Multiclass diagnosis | Anomaly detection | Temporal anomaly | Severity | Cross-robot | Cross-dataset | Trajectory anomaly classification |
|---|---|---|---|---|---|---|---|---|
| UCI Robot Execution Failures | SUPPORTED | SUPPORTED | SUPPORTED with limitations | NOT SUPPORTED | EXPERIMENTAL index only | NOT SUPPORTED | NOT SUPPORTED | NOT SUPPORTED |
| Handover Failure Detection | SUPPORTED | SUPPORTED | NOT EVALUATED | NOT SUPPORTED | NOT SUPPORTED | TESTED: not demonstrated | NOT SUPPORTED | NOT SUPPORTED |
| UR3 CobotOps | SUPPORTED | NOT SUPPORTED | SUPPORTED | SUPPORTED | NOT SUPPORTED | NOT SUPPORTED: one robot | NOT SUPPORTED | NOT SUPPORTED |
| voraus-AD | SUPPORTED | SUPPORTED | SUPPORTED | NOT SUPPORTED | NOT SUPPORTED | NOT SUPPORTED: one robot | NOT SUPPORTED | NOT SUPPORTED |
| KUKA LWR4+ Joint Torque Collisions | SUPPORTED | SUPPORTED | NOT SUPPORTED | NOT SUPPORTED | NOT SUPPORTED | NOT SUPPORTED: one robot | NOT SUPPORTED | NOT SUPPORTED |
| AURSAD | SUPPORTED | SUPPORTED | SUPPORTED | NOT SUPPORTED | NOT SUPPORTED | NOT SUPPORTED: one robot | NOT SUPPORTED | NOT SUPPORTED |
| ME-AD | NOT SUPPORTED | NOT SUPPORTED | SUPPORTED | SUPPORTED | NOT SUPPORTED | NOT SUPPORTED: one robot | NOT SUPPORTED | NOT SUPPORTED |

Trajectory anomaly classification is not supported because no dataset labels trajectories as anomalous separately from failures. Temporal anomaly detection is supported where labels follow time: UR3 events within a session and ME-AD degradation cycles.
