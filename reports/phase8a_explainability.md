# Phase 8A Explainability

Importance was measured on validation data, never on test data. All features from one sensor signal were shuffled together, and the drop in macro F1 was averaged over 5 shuffles. Per-class F1 drops are in `reports/phase8a_artifacts/explain_class_importance.csv`.

Importance shows what a model relies on. It does not show physical cause.

## Signal importance

### UR3 CobotOps: grip_lost

| Signal | Macro F1 drop when shuffled | SD |
|---|---|---|
| Current_J1 | 0.154 | 0.028 |
| Current_J2 | 0.120 | 0.037 |
| Speed_J5 | 0.103 | 0.026 |
| Current_J4 | 0.064 | 0.029 |
| Current_J3 | 0.057 | 0.024 |

### UR3 CobotOps: protective_stop

| Signal | Macro F1 drop when shuffled | SD |
|---|---|---|
| Current_J2 | 0.131 | 0.029 |
| Speed_J5 | 0.098 | 0.018 |
| Current_J5 | 0.057 | 0.017 |
| Current_J1 | 0.053 | 0.019 |
| Current_J3 | 0.034 | 0.005 |

### voraus-AD: failure_diagnosis_unseen_settings

| Signal | Macro F1 drop when shuffled | SD |
|---|---|---|
| supply_voltage | 0.186 | 0.019 |
| torque_sensor_b | 0.079 | 0.021 |
| torque_sensor_a | 0.073 | 0.004 |
| robot_voltage | 0.062 | 0.006 |
| brake_voltage | 0.033 | 0.012 |

### KUKA LWR4+ Joint Torque Collisions: contact_classification

| Signal | Macro F1 drop when shuffled | SD |
|---|---|---|
| joint4 | 0.132 | 0.004 |
| joint7 | 0.131 | 0.005 |
| joint3 | 0.060 | 0.004 |
| joint6 | 0.048 | 0.002 |
| joint1 | 0.025 | 0.002 |

### AURSAD: screw_failure_diagnosis

| Signal | Macro F1 drop when shuffled | SD |
|---|---|---|
| actual_TCP_force | 0.287 | 0.008 |
| actual_current | 0.098 | 0.008 |
| actual_tool_accelerometer | 0.051 | 0.013 |
| actual_qd | 0.017 | 0.011 |


## Model-internal importance

Impurity importance is reported for tree models. TreeSHAP is reported only for Random Forest models, on 200 validation rows.

| Dataset | Task | Method | Feature | Value |
|---|---|---|---|---|
| UR3 CobotOps | grip_lost | impurity importance | Current_J1_roll_std | 0.1187 |
| UR3 CobotOps | grip_lost | impurity importance | Current_J1_roll_mean | 0.1105 |
| UR3 CobotOps | grip_lost | impurity importance | Current_J3_roll_std | 0.0772 |
| UR3 CobotOps | grip_lost | impurity importance | Current_J4_roll_std | 0.0655 |
| UR3 CobotOps | grip_lost | impurity importance | Current_J2_roll_mean | 0.0653 |
| UR3 CobotOps | grip_lost | impurity importance | Current_J2 | 0.0426 |
| UR3 CobotOps | grip_lost | impurity importance | Current_J3_roll_mean | 0.0331 |
| UR3 CobotOps | grip_lost | impurity importance | Current_J2_roll_std | 0.0321 |
| UR3 CobotOps | grip_lost | impurity importance | Current_J3 | 0.0297 |
| UR3 CobotOps | grip_lost | impurity importance | Tool_current_roll_std | 0.0271 |
| UR3 CobotOps | grip_lost | mean absolute TreeSHAP (200 validation rows) | Current_J1_roll_std | 0.0654 |
| UR3 CobotOps | grip_lost | mean absolute TreeSHAP (200 validation rows) | Current_J1_roll_mean | 0.0514 |
| UR3 CobotOps | grip_lost | mean absolute TreeSHAP (200 validation rows) | Current_J2_roll_mean | 0.0384 |
| UR3 CobotOps | grip_lost | mean absolute TreeSHAP (200 validation rows) | Current_J4_roll_std | 0.0363 |
| UR3 CobotOps | grip_lost | mean absolute TreeSHAP (200 validation rows) | Current_J3_roll_std | 0.0363 |
| UR3 CobotOps | grip_lost | mean absolute TreeSHAP (200 validation rows) | Current_J2 | 0.0257 |
| UR3 CobotOps | grip_lost | mean absolute TreeSHAP (200 validation rows) | Current_J2_roll_std | 0.0219 |
| UR3 CobotOps | grip_lost | mean absolute TreeSHAP (200 validation rows) | Current_J3_roll_mean | 0.0204 |
| UR3 CobotOps | grip_lost | mean absolute TreeSHAP (200 validation rows) | Speed_J5 | 0.0184 |
| UR3 CobotOps | grip_lost | mean absolute TreeSHAP (200 validation rows) | Current_J3 | 0.0180 |
| voraus-AD | failure_diagnosis_unseen_settings | impurity importance | robot_voltage_mean | 0.0243 |
| voraus-AD | failure_diagnosis_unseen_settings | impurity importance | supply_voltage_6_rms | 0.0241 |
| voraus-AD | failure_diagnosis_unseen_settings | impurity importance | supply_voltage_2_mean | 0.0230 |
| voraus-AD | failure_diagnosis_unseen_settings | impurity importance | supply_voltage_1_rms | 0.0228 |
| voraus-AD | failure_diagnosis_unseen_settings | impurity importance | motor_position_3_min | 0.0212 |
| voraus-AD | failure_diagnosis_unseen_settings | impurity importance | robot_voltage_rms | 0.0211 |
| voraus-AD | failure_diagnosis_unseen_settings | impurity importance | supply_voltage_2_rms | 0.0211 |
| voraus-AD | failure_diagnosis_unseen_settings | impurity importance | supply_voltage_4_mean | 0.0208 |
| voraus-AD | failure_diagnosis_unseen_settings | impurity importance | supply_voltage_6_mean | 0.0203 |
| voraus-AD | failure_diagnosis_unseen_settings | impurity importance | supply_voltage_1_mean | 0.0202 |
| voraus-AD | failure_diagnosis_unseen_settings | mean absolute TreeSHAP (200 validation rows) | supply_voltage_2_mean | 0.0076 |
| voraus-AD | failure_diagnosis_unseen_settings | mean absolute TreeSHAP (200 validation rows) | supply_voltage_6_rms | 0.0071 |
| voraus-AD | failure_diagnosis_unseen_settings | mean absolute TreeSHAP (200 validation rows) | supply_voltage_1_rms | 0.0065 |
| voraus-AD | failure_diagnosis_unseen_settings | mean absolute TreeSHAP (200 validation rows) | supply_voltage_4_mean | 0.0064 |
| voraus-AD | failure_diagnosis_unseen_settings | mean absolute TreeSHAP (200 validation rows) | supply_voltage_3_mean | 0.0062 |
| voraus-AD | failure_diagnosis_unseen_settings | mean absolute TreeSHAP (200 validation rows) | supply_voltage_3_rms | 0.0062 |
| voraus-AD | failure_diagnosis_unseen_settings | mean absolute TreeSHAP (200 validation rows) | supply_voltage_4_rms | 0.0059 |
| voraus-AD | failure_diagnosis_unseen_settings | mean absolute TreeSHAP (200 validation rows) | supply_voltage_5_rms | 0.0059 |
| voraus-AD | failure_diagnosis_unseen_settings | mean absolute TreeSHAP (200 validation rows) | supply_voltage_5_mean | 0.0057 |
| voraus-AD | failure_diagnosis_unseen_settings | mean absolute TreeSHAP (200 validation rows) | supply_voltage_2_rms | 0.0057 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | impurity importance | joint6_diff_peak | 0.0820 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | impurity importance | joint4_rms | 0.0751 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | impurity importance | joint4_std | 0.0720 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | impurity importance | joint5_diff_peak | 0.0659 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | impurity importance | joint4_range | 0.0602 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | impurity importance | joint3_diff_peak | 0.0494 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | impurity importance | joint4_max | 0.0492 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | impurity importance | joint6_std | 0.0486 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | impurity importance | joint7_diff_peak | 0.0420 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | impurity importance | joint4_diff_peak | 0.0375 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | mean absolute TreeSHAP (200 validation rows) | joint7_diff_std | 0.0459 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | mean absolute TreeSHAP (200 validation rows) | joint4_std | 0.0452 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | mean absolute TreeSHAP (200 validation rows) | joint7_diff_peak | 0.0434 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | mean absolute TreeSHAP (200 validation rows) | joint4_range | 0.0419 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | mean absolute TreeSHAP (200 validation rows) | joint4_max | 0.0331 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | mean absolute TreeSHAP (200 validation rows) | joint3_diff_peak | 0.0280 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | mean absolute TreeSHAP (200 validation rows) | joint5_diff_peak | 0.0254 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | mean absolute TreeSHAP (200 validation rows) | joint4_rms | 0.0254 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | mean absolute TreeSHAP (200 validation rows) | joint6_diff_peak | 0.0224 |
| KUKA LWR4+ Joint Torque Collisions | contact_classification | mean absolute TreeSHAP (200 validation rows) | joint6_std | 0.0224 |

The prediction interface also returns a local explanation for each request, by replacing one signal at a time with its training median.
