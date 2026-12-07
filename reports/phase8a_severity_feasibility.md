# Phase 8A Severity Feasibility

Severity estimation needs severity labels or calibrated damage measurements. None of the additional datasets provides either, so no severity model was built. The UCI Experimental Abnormality Severity Index was not applied to other datasets, because it was designed for UCI windows and has no ground truth elsewhere.

| Dataset | Severity labels or ordered categories | Calibration | Decision |
|---|---|---|---|
| UCI Robot Execution Failures | No severity labels; LP3 categories describe outcomes, not damage | Uncalibrated counts | EXPERIMENTAL index from Phase 5 only |
| Handover Failure Detection | No | Units undocumented | NOT SUPPORTED |
| UR3 CobotOps | No | Undocumented units | NOT SUPPORTED |
| voraus-AD | No. Anomaly variants are recording settings, not documented severity levels | Documented units | NOT SUPPORTED |
| KUKA LWR4+ Joint Torque Collisions | No | Torque in Nm | NOT SUPPORTED |
| AURSAD | No. Failure types are categories without an order | Undocumented units | NOT SUPPORTED |
| ME-AD | No. Degradation is progressive, but only healthy and faulty cycle ranges are labelled | Torque in Nm | NOT SUPPORTED. The anomaly score trend is descriptive only |

The ME-AD Task 1 detector score rises weakly over unlabelled cycles (Spearman rho 0.341), but without labelled wear levels this cannot be called a severity estimate.
