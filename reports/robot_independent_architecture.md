# Robot-Independent Architecture & Configurable Sensor Ingestion Layer

**Project**: Intelligent Robot Health Monitoring and Failure Prognosis Using Machine Learning  
**Phase**: Phase 2 — Architectural Abstraction & Cross-Platform Generalization  
**Auditor**: Multidisciplinary Autonomous Robotics & ML Engineering Team  
**Date**: November 2026  

---

## 1. Architectural Philosophy

A primary limitation of academic robot health monitoring models is their rigid coupling to a specific robot hardware configuration (e.g., hard-coded channel orders, specific sampling frequencies, or fixed sensor placement). 

To achieve the proposed project contribution of a **Domain-Adaptive Robot Health Intelligence Framework**, we designed a modular **Sensor Abstraction Layer (SAL)**.

```mermaid
flowchart TD
    subgraph HeterogeneousRobots["Heterogeneous Robot Data Ingestion"]
        R1["Unimation Industrial Robot (UCI)<br>47.6 Hz, ADC Counts, Post-Failure Window"]
        R2["Toyota HSR Mobile Robot<br>100 Hz Load Cell, Newtons/Nm, Full Trajectory"]
        R3["Kinova Gen3 Manipulator<br>Joint Torque Inverse Wrench, High Noise Floor"]
        R4["Future Robot Platform (e.g. UR5 / Franka)<br>ROS / ROS2 Sensor Topic Stream"]
    end

    subgraph SensorAbstractionLayer["Sensor Abstraction Layer (SAL) - config/sensor_mapping_schema.json"]
        M1["Channel Mapper (Standardized Fx, Fy, Fz, Tx, Ty, Tz)"]
        M2["Platform Baseline Standardizer (Z-Score per Platform)"]
        M3["Temporal Resampler & Window Slicer (Uniform Frame Rate)"]
    end

    subgraph InvariantFeatureEngine["Physics-Informed Invariant Feature Engine"]
        F1["Resultant Force Norm ||F(t)|| (Frame Invariant)"]
        F2["Resultant Torque Norm ||T(t)|| (Frame Invariant)"]
        F3["Kinetic Energy Envelopes & Shear-Moment Coupling"]
    end

    subgraph HealthIntelligenceCore["Multi-Stage Health Intelligence Core"]
        S1["Stage 1: Anomaly Detection Gating"]
        S2["Stage 2: Multi-Class Diagnostic Classifier"]
        S3["Stage 3: Physical Severity Index (PSI)"]
        S4["Explainable AI Attribution (XAI)"]
    end

    HeterogeneousRobots --> SensorAbstractionLayer
    SensorAbstractionLayer --> InvariantFeatureEngine
    InvariantFeatureEngine --> HealthIntelligenceCore
```

---

## 2. Common Sensor Schema (`config/sensor_mapping_schema.json`)

The system ingests sensor streams into a canonical JSON representation:
- `robot_id`: Unique platform identifier (`Toyota_HSR`, `Kinova_Gen3`, `Unimation_PUMA`).
- `sensor_id`: Hardware source (`wrist_load_cell`, `simulated_joint_wrench`).
- `sensor_type`: Modality class (`wrench`, `joint_state`, `imu`, `optical_flow`).
- `channel_name`: Canonical axis identifier ($F_x, F_y, F_z, T_x, T_y, T_z$).
- `timestamp_sec`: High-precision timestamp.
- `value`: Raw or calibrated scalar reading.
- `unit`: SI unit (`N`, `Nm`) or raw integer count (`ADC_counts`).
- `sampling_rate_hz`: Nominal acquisition frequency.
- `trial_id`: Contextual execution identifier.

---

## 3. Resolving Cross-Robot Domain Shifts Without Model Retraining

1. **Unit Scaling Resolution**:
   - UCI operates in ADC integer counts ($[-3617, 1016]$).
   - Handover operates in Newtons and Newton-meters ($[-50, 50]$).
   - *SAL Solution*: The standardizer applies per-platform Z-score normalization $\tilde{\mathbf{w}} = \frac{\mathbf{w} - \boldsymbol{\mu}_{\text{platform}}}{\boldsymbol{\sigma}_{\text{platform}}}$ using baseline parameters recorded during nominal execution.

2. **Coordinate Frame Rotation Invariance**:
   - The mounting orientation of end-effector load cells varies across robot models.
   - *SAL Solution*: In addition to individual channels, the feature engine extracts spatial resultant magnitudes:
     $$F(t) = \sqrt{F_x(t)^2 + F_y(t)^2 + F_z(t)^2}, \quad T(t) = \sqrt{T_x(t)^2 + T_y(t)^2 + T_z(t)^2}$$
     Because vector norms are invariant under 3D Cartesian frame rotations ($\|\mathbf{R}\mathbf{F}\|_2 = \|\mathbf{F}\|_2$ for any rotation matrix $\mathbf{R} \in \text{SO}(3)$), models trained on resultant norms are inherently robust to wrist sensor mounting angles.

3. **Sampling Frequency Heterogeneity**:
   - The resampler module interpolates or aggregates raw high-frequency sensor readings (e.g. 100 Hz) into standardized temporal observation windows matching model expectations.

---

## 4. Verification and Roadmap
- Schema configuration is active in `config/sensor_mapping_schema.json`.
- Tested against sample trials of Kinova Gen3 (`trial0000`) and Toyota HSR (`trial0002`).
- Enables future deployment onto physical collaborative arms (e.g., Universal Robots UR5e or Franka Emika Panda) via straightforward JSON channel configuration.
