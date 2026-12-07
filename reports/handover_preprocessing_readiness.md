# Handover Failure Detection Dataset: Preprocessing Readiness & Technical Audit

**Project**: Intelligent Robot Health Monitoring and Failure Prognosis Using Machine Learning  
**Phase**: Phase 2 — Handover Modality & Readiness Audit  
**Auditor**: Multidisciplinary Autonomous Robotics & ML Engineering Team  
**Date**: November 2026  

---

## 1. Executive Status: Ready vs Blocked

| Component | Technical Status | Details |
|---|---|---|
| **Dataset Metadata** | **READY** | `class_names.json`, `wrench_stats.json`, and `datasheet.pdf` fully parsed and integrated. |
| **Validation Set Archive** | **READY** | `val_set.tar.gz` (1.48 GB, 101 trials) and `val_labels.tar.gz` (101 trials) 100% matched. |
| **Test Set Archive** | **READY** | `test_set.tar.gz` (2.11 GB, 151 trials) and `test_labels.tar.gz` (151 trials) 100% matched. |
| **Sample Training Trials** | **READY** | `sample_training_set.tar.gz` (57.17 MB, 2 full trials: `trial0000`, `trial0002`) ready for format verification and feature testing. |
| **Full Training Sensor Archive** | **BLOCKED** | `training_set.tar.gz` (335 missing trials) is **ABSENT** from the workspace disk. |
| **Supervised Model Training** | **STRICTLY BLOCKED** | **Zero model training permitted on validation or test sets.** Training must await `training_set.tar.gz` acquisition. |

---

## 2. In-Depth Inspection of Sample Training Trials

Forensic extraction of `sample_training_set.tar.gz` verified the multimodal sensor streams for two complete robotic handover executions:

### Trial 0000 Profile
- **Task**: Human-to-Robot Handover (H2R).
- **Robot Platform**: Kinova Gen3 (7-DOF arm).
- **Ground Truth Outcome**: Outcome = 3 (`drop`).
- **Synchronized Sensor Streams**:
  - `head_cam.mp4`: 313 frames of RGB video ($\approx 10.43$ seconds at 30 fps).
  - `flow/`: 312 optical flow vector image pairs (`frameXXXX_x.jpg` and `frameXXXX_y.jpg`).
  - `i3d_kinetics_rgb.npy`: $(313, 1024)$ float32 deep spatio-temporal video features.
  - `i3d_kinetics_flow.npy`: $(312, 1024)$ float32 motion features.
  - `wrench.npy`: $(1142, 6)$ float64 raw wrist wrench ($F_x, F_y, F_z, T_x, T_y, T_z$) sampled at $\approx 110$ Hz.
  - `wrench_resampled.npy`: $(313, 6)$ float64 wrench resampled to match the 30 Hz camera frame rate.
  - `joint_positions.npy`: $(1143, 13)$ float64 joint encoder angles.
  - `joint_velocities.npy`: $(1143, 13)$ float64 joint angular velocities.
  - `joint_efforts.npy`: $(1143, 13)$ float64 joint actuator torques / efforts.
  - `robot_actions.npy`: $(313,)$ int64 robot state sequence ($0=\text{idle}, 1=\text{approach}, 2=\text{interact}, 3=\text{retract}, 4=\text{post-idle}$).
  - `human_activity.npy`: $(313,)$ int64 human behavioral state sequence ($0=\text{idle}, 1=\text{approach}, 2=\text{interact}, 3=\text{retract}, 4=\text{post-idle}, 5=\text{not released}, 6=\text{dropped}$).

### Trial 0002 Profile
- **Task**: Robot-to-Human Handover (R2H).
- **Robot Platform**: Toyota Human Support Robot (HSR).
- **Ground Truth Outcome**: Outcome = 1 (`no approach`).
- **Characteristics**: Human participant failed to approach the robot arm during its presentation phase.

---

## 3. Platform Domain Discrepancy (HSR vs Kinova)

The baseline wrench statistics in `wrench_stats.json` prove substantial domain divergence:
- **Toyota HSR**: Hardware 6-axis load cell at wrist.
  - Force Std: $\sigma \in [1.13, 2.20]$ N. Torque Std: $\sigma \in [0.02, 0.15]$ Nm.
- **Kinova Gen3**: Simulated wrench computed from joint torque inverse dynamics.
  - Force Std: $\sigma \in [2.28, 3.44]$ N. Torque Std: $\sigma \in [0.35, 0.46]$ Nm (higher noise floor).
- **Normalization Directive**: Each robot must be standardized independently against its platform baseline stats prior to domain adaptation or feature fusion.

---

## 4. Engineering Conclusion & Next Steps for Handover Data

1. **Format Validation Succeeded**: Data loader `preprocessing/handover_loader.py` successfully reads and parses the complex multimodal structure.
2. **Held-Out Integrity Maintained**: Validation and test archives remain strictly segregated and unextracted on disk.
3. **External Validation Readiness**: Once models are trained on Dataset A, Handover sample trials provide immediate validation of the **Robot-Independent Sensor Abstraction Layer**.
