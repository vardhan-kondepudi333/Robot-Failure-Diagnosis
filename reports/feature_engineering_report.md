# Advanced Feature Engineering & Time-Series Investigation Report

**Project**: Intelligent Robot Health Monitoring and Failure Prognosis Using Machine Learning  
**Phase**: Phase 2 — Multi-Modal Feature Extraction & Temporal Dynamics  

## 1. Feature Representations Overview

| Dataset | Samples | Original Raw Dim | Statistical Dim | Physics-Informed Dim | Time-Series Dim | Total Combined Dim |
|---|---|---|---|---|---|---|
| LP1 | 88 | 90 | 90 | 13 | 19 | 122 |
| LP2 | 47 | 90 | 90 | 13 | 19 | 122 |
| LP3 | 47 | 90 | 90 | 13 | 19 | 122 |
| LP4 | 117 | 90 | 90 | 13 | 19 | 122 |
| LP5 | 162 | 90 | 90 | 13 | 19 | 122 |


## 2. Representation Taxonomy

Four distinct feature spaces have been engineered and stored for each learning problem:

1. **Representation A (Raw 90-Dim)**: The 15 discrete time samples across 6 channels ($15 \times 6 = 90$), preserving raw sensor signal values directly from the acquisition buffer.
2. **Representation B (Statistical 90-Dim)**: 15 statistical moments per channel (Mean, Std, Var, Min, Max, Median, Range, RMS, Peak-to-Peak, Skewness, Kurtosis, Energy, Diff Mean, Diff Std, Max Absolute). Reduces noise sensitivity while summarizing amplitude and dispersion.
3. **Representation C (Physics-Informed 13-Dim)**: Coordinate-invariant kinetic norms: Resultant Force $F = \sqrt{F_x^2 + F_y^2 + F_z^2}$, Resultant Torque $T = \sqrt{T_x^2 + T_y^2 + T_z^2}$, Peak Impact Impulse, Shear-Moment Cross Coupling ($F_x T_y - F_y T_x$), Axial vs Lateral Dominance Ratio, and Torsional Yaw Ratio.
4. **Representation D (Combined 122-Dim)**: Complete concatenation of Statistical (90) + Physics (13) + Temporal Dynamics (19) features for comprehensive machine learning benchmark comparison.

## 3. Time-Series Dynamics Findings

- The 15 time steps represent a uniform 315 ms post-failure observation window (sampling rate $\approx 47.6$ Hz, $\Delta t = 21$ ms).
- **Temporal Slopes**: Obstruction failures display distinct progressive positive force slopes (sustained accumulation of elastic strain), whereas collisions display near-zero or negative slopes post-impact (instantaneous shock followed by mechanical rebound).
- **Prognostics Honesty**: Because observations were collected strictly *after* failure detection, temporal features classify and diagnose failure characteristics post-event. They cannot be used to claim failure prediction before the event.
