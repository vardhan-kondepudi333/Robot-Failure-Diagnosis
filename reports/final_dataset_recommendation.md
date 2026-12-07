# Final Dataset Strategy & Scientific Recommendation

**Project**: Intelligent Robot Health Monitoring and Failure Prognosis Using Machine Learning  
**Phase**: Phase 1 — Comprehensive Dataset Audit and Research Foundation  
**Auditor**: Senior Robotics Engineer, Data Scientist & ML Researcher  

---

## 1. Primary Dataset Selection: Dataset A (UCI Robot Execution Failures)

### Scientific Justification
**Dataset A (UCI Robot Execution Failures)** is definitively selected as the **Primary Dataset** for model development, algorithmic baseline creation, and initial validation in Phase 2 through Phase 6.

1. **Complete Local Availability**: All five learning problems (LP1 through LP5, 463 complete records) are locally present, verified, uncorrupted, and 100% complete with zero missing values.
2. **Benchmark Maturity & Reproducibility**: The UCI Robot Execution Failures benchmark has a rich, well-established historical citation record in robotics and applied machine learning (Seabra Lopes & Camarinha-Matos), allowing direct comparison against published baseline benchmarks.
3. **High Signal-to-Noise Dynamics**: Fast sampling rate relative to the event window ($\Delta t = 21$ ms, $T=15$ steps) captures rapid mechanical impact impulses and transient contact physics.
4. **Structured Task Subsets**:
   - **LP1 (88 records)**: Approach to grasp (obstruction vs collision) — ideal for baseline diagnostic benchmarking.
   - **LP2/LP3 (47 records)**: Paired failure mode and physical displacement — ideal for developing and validating the **Physical Severity Index (PSI)**.
   - **LP5 (164 records)**: Complex motion with part — ideal for multi-class hierarchical classification.

---

## 2. Secondary Dataset Selection: Dataset B (Handover Failure Detection)

### Scientific Justification
**Dataset B (Handover Failure Detection Dataset)** is designated as the **Secondary Validation & Domain Adaptation Dataset**.

1. **Multi-Robot Domain Generalization**: Uniquely contains identical tasks executed across two distinct robot platforms (Toyota HSR vs Kinova Gen3), enabling rigorous evaluation of cross-robot sensor normalization.
2. **Multimodal Richness**: Offers synchronized wrist wrench, joint states, optical flow, and egocentric camera video.
3. **Temporal Failure Anticipation**: Contains the pre-failure operational trajectory (approach and interact phases), supporting prognostic early-warning research that Dataset A cannot support.

### Operational Constraint & Prerequisite for Phase 2+
- The complete training archive (`training_set.tar.gz`, containing 335 training trials) is currently missing from the workspace. Only `sample_training_set.tar.gz` (2 sample trials) is available.
- **Rule**: Validation (`val_set.tar.gz`) and test (`test_set.tar.gz`) partitions must **not** be used for model training. Handover data will serve for:
  1. Feature extraction testing on the 2 training sample trials.
  2. Zero-shot anomaly detection transfer from UCI models onto Handover nominal trials.
  3. Full supervised training only once `training_set.tar.gz` is acquired and verified.

---

## 3. Gap Analysis: Missing Data Requirements for Advanced Objectives

To realize the long-term 12-phase research vision, the following external data acquisitions are recommended:

| Research Objective | Current Data Limitation | Missing Data Requirement | Candidate External Dataset / Solution |
|---|---|---|---|
| **Full Handover Supervised Training** | `training_set.tar.gz` absent (only 2 sample trials locally available) | The full 335-trial training archive from Zenodo record 10708763 | Download `training_set.tar.gz` (approx. 5–7 GB) with user authorization |
| **Continuous Remaining Useful Life (RUL)** | Both datasets contain discrete episodic runs ($0.3 - 15$ s); zero wear degradation data | Run-to-failure continuous sensor degradation trajectories over hundreds of operating hours | Acquire NASA C-MAPSS turbofan degradation benchmark or FEMTO-ST / PRONOSTIA bearing run-to-failure dataset |
| **Continuous Mechanical Damage Severity** | LP3 provides discrete categorical displacement (`ok`, `moved`, `lost`); no continuous sensor load cell strain | High-precision strain gauge or mechanical crack propagation logs | Instrument physical lab manipulator or simulate in Gazebo/Isaac Sim with calibrated finite-element stress modeling |
| **Broad Multi-Platform Cross-Robot Generalization** | Only 3 robot types represented (Unimation PUMA, Toyota HSR, Kinova Gen3) | Standardized manipulation benchmarks across industrial collaborative arms (e.g., UR5e, Franka Emika Panda) | Incorporate BridgeData V2, DROID, or Franka manipulation wrench logs |

---

## 4. Phase-by-Phase Roadmap Recommendations

```mermaid
flowchart LR
    P1["Phase 1 (Done)\nDataset Audit &\nScientific Foundation"] --> P2["Phase 2\nPhysics-Informed\nFeature Engineering"]
    P2 --> P3["Phase 3\nStage-1 Anomaly\nDetection Gating"]
    P3 --> P4["Phase 4\nStage-2 Multi-Class\nDiagnostic Classifier"]
    P4 --> P5["Phase 5\nStage-3 Physical\nSeverity Index (PSI)"]
    P5 --> P6["Phase 6\nExplainable AI (XAI)\nKinetic Attribution"]
```

1. **Phase 2 (Feature Engineering)**: Compute invariant physics features (resultant forces, torque magnitudes, spectral energy, wavelets, and cross-channel couplings) across UCI LP1–LP5.
2. **Phase 3 (Stage-1 Anomaly Detection)**: Train unsupervised anomaly detectors solely on "normal" / "ok" instances.
3. **Phase 4 (Stage-2 Diagnostic Classification)**: Train multi-class classifiers with duplicate-aware group cross-validation.
4. **Phase 5 (Stage-3 Severity Index)**: Calibrate the Physical Severity Index against LP3 ground-truth part movement.
5. **Phase 6 (Explainability)**: Implement SHAP and Integrated Gradients mapping model decisions back to specific physical wrench axes.
