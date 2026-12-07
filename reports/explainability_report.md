# Explainable AI (XAI) & Sensor Attribution Report

**Project**: Intelligent Robot Health Monitoring and Failure Prognosis Using Machine Learning  
**Phase**: Phase 4 — Model Interpretability & Channel Contribution Analysis  

## 1. Multi-Metric Attribution Analysis (LP1 — Physics Feature Space)

The best-performing model on LP1 (Random Forest on `Exp_C_Physics_13`, Macro F1 = 0.9643) was evaluated using Gini Impurity (MDI), Permutation Importance, and TreeSHAP values:

| Feature Name | Gini Importance | Permutation Mean | Permutation Std | Mean Absolute SHAP |
|---|---|---|---|---|
| `F_kinetic_energy` | 0.1348 | 0.0011 | 0.0034 | **0.0576** |
| `F_resultant_max` | 0.1342 | 0.0000 | 0.0000 | **0.0587** |
| `F_resultant_mean` | 0.1248 | 0.0091 | 0.0045 | **0.0516** |
| `T_resultant_std` | 0.1091 | 0.0000 | 0.0000 | **0.0491** |
| `F_resultant_std` | 0.0928 | 0.0000 | 0.0000 | **0.0369** |
| `T_resultant_max` | 0.0861 | 0.0000 | 0.0000 | **0.0340** |
| `lateral_force_mean` | 0.0782 | 0.0000 | 0.0000 | **0.0340** |
| `vertical_force_dominance_ratio` | 0.0603 | 0.0000 | 0.0000 | **0.0270** |
| `T_rotational_energy` | 0.0497 | 0.0000 | 0.0000 | **0.0178** |
| `peak_impact_magnitude` | 0.0493 | 0.0000 | 0.0000 | **0.0226** |
| `T_resultant_mean` | 0.0447 | 0.0045 | 0.0056 | **0.0183** |
| `cross_channel_moment_coupling` | 0.0288 | 0.0000 | 0.0000 | **0.0093** |
| `torsional_torque_ratio` | 0.0073 | 0.0000 | 0.0000 | **0.0026** |

## 2. Sensor Channel Dominance Analysis (LP4 — Approach to Ungrasp)

| Sensor Channel | Physical Axis | Total Gini Importance Contribution | Dominant Failure Signature |
|---|---|---|---|
| **Fz** | Vertical compression/rebound | **0.3012 (30.1%)** | Compressive collision shocks |
| **Fx** | Lateral shear | **0.2061 (20.6%)** | Compressive collision shocks |
| **Ty** | Wrist bending/torsion | **0.1450 (14.5%)** | Compressive collision shocks |
| **Fy** | Lateral shear | **0.1411 (14.1%)** | Compressive collision shocks |
| **Tz** | Wrist bending/torsion | **0.1228 (12.3%)** | Compressive collision shocks |
| **Tx** | Wrist bending/torsion | **0.0838 (8.4%)** | Compressive collision shocks |

## 3. Scientific Distinctions & Causality Warning

- **Attribution $\ne$ Physical Causality**: A high SHAP or Gini importance indicates that a sensor channel correlates strongly with class discrimination. It does **not** prove that the sensor caused the mechanical failure.
- **Mechanical Coupling Insight**: The prominence of $F_z$ features (`Fz_min`, `Fz_rms`) alongside $T_y$ moments directly confirms the physical lever arm reaction: when the robot tip collides along the Z-axis, a corresponding bending moment is induced at the wrist load cell.
