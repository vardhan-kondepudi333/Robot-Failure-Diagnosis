# Comprehensive Sensor Analysis Report: Kinematic & Dynamic Load Signals

**Project**: Intelligent Robot Health Monitoring and Failure Prognosis Using Machine Learning  
**Phase**: Phase 1 — Comprehensive Dataset Audit and Research Foundation  
**Auditor**: Senior Robotics Engineer, Data Scientist & ML Researcher  

---

## 1. Overview of Sensor Channels and Modalities

This report investigates the kinematic, force, and torque profiles captured across both robotic manipulation benchmarks.
- **Dataset A (UCI LP1–LP5)**: 6-axis Wrist Force/Torque sensor mounted on a robotic manipulator performing peg-in-hole assembly, recorded over $T=15$ discrete samples ($\Delta t = 21$ ms, total duration = 315 ms).
- **Dataset B (Handover)**: Multimodal sensing suite including 6-axis wrist wrench ($F_x, F_y, F_z, T_x, T_y, T_z$), robot joint states (13 DOFs: positions, velocities, efforts), optical flow, RGB video frames, and high-level behavioral state sequences.

---

## 2. Dataset A: Signal Statistics by Learning Problem (LP1 to LP5)

The force and torque signals across the 463 observations of Dataset A were evaluated across individual channels and composite norms:

$$\text{RMS} = \sqrt{\frac{1}{N \cdot T} \sum_{i=1}^N \sum_{t=1}^T x_{i,t}^2}$$

$$\text{Range} = x_{\max} - x_{\min}$$

### 2.1 Summary Metrics Table

| Dataset | Channel Group | Mean | Standard Deviation ($\sigma$) | Minimum | Maximum | Dynamic Range | RMS | Physical Context |
|---|---|---|---|---|---|---|---|---|
| **LP1** | Forces ($F_x, F_y, F_z$) | -40.549 | 213.242 | -1,547 | 342 | 1,889 | 217.063 | Approach to grasp (obstruction/collision) |
| **LP1** | Torques ($T_x, T_y, T_z$) | -14.226 | 105.295 | -672 | 686 | 1,358 | 106.251 | Moment generated upon off-axis contact |
| **LP2** | Forces ($F_x, F_y, F_z$) | +26.157 | 43.206 | -136 | 361 | 497 | 50.507 | Part transfer (lower velocity, gentle friction) |
| **LP2** | Torques ($T_x, T_y, T_z$) | -8.993 | 40.065 | -423 | 756 | 1,179 | 41.062 | Torsional slip and lateral contact |
| **LP3** | Forces ($F_x, F_y, F_z$) | +26.157 | 43.206 | -136 | 361 | 497 | 50.507 | Identical to LP2 (post-transfer state) |
| **LP3** | Torques ($T_x, T_y, T_z$) | -8.993 | 40.065 | -423 | 756 | 1,179 | 41.062 | Identical to LP2 (post-transfer state) |
| **LP4** | Forces ($F_x, F_y, F_z$) | -56.632 | 351.640 | -3,617 | 462 | 4,079 | 356.172 | Approach to ungrasp (severe vertical impact) |
| **LP4** | Torques ($T_x, T_y, T_z$) | +0.246 | 62.932 | -824 | 1,016 | 1,840 | 62.933 | Rotational binding in part release |
| **LP5** | Forces ($F_x, F_y, F_z$) | -32.904 | 300.252 | -3,617 | 462 | 4,079 | 302.049 | Motion with part (composite impacts) |
| **LP5** | Torques ($T_x, T_y, T_z$) | -2.405 | 57.475 | -824 | 1,016 | 1,840 | 57.525 | Rotational binding across composite tasks |

---

### 2.2 Detailed Channel-by-Channel Analysis (LP1)

In LP1 (88 instances: 21 normal, 17 collision, 16 front collision, 34 obstruction):
- **Normal Execution**:
  - Force signals remain steady within tight bounds: $F_x \in [-3, 1]$, $F_y \in [-4, 3]$, $F_z \in [51, 70]$.
  - The positive $F_z$ bias ($\mu \approx 62$) corresponds to the gravitational load and constant contact force during standard downward approach.
  - Torques are close to zero: $T_x \in [-10, 3]$, $T_y \in [-5, 4]$, $T_z \in [-1, 0]$.
- **Collision Failures**:
  - Characterized by high-frequency transient shocks. $F_z$ drops abruptly (compressive impact) reaching down to $-1,547$.
  - Sharp counter-torques emerge ($T_x, T_y$ spiking to $\pm 600$) due to mechanical levering around the wrist pivot point.
- **Obstruction Failures**:
  - Unlike sharp collisions, obstructions show monotonic force ramps: sustained resistive forces build over consecutive time steps $t_5 \to t_{15}$.

---

### 2.3 Sensor Cross-Talk and Autocorrelation Findings

Refer to generated heatmap: `reports/figures/uci_correlation_heatmap.png`.

1. **Temporal Autocorrelation**:
   - For any given channel (e.g., $F_z$), adjacent time samples $t_k$ and $t_{k+1}$ exhibit extreme autocorrelation ($r \approx 0.94 - 0.98$).
   - Even across the full 315 ms window, $t_1$ and $t_{15}$ maintain correlation $r > 0.72$.
   - **Implication**: Treating the 15 time steps as 15 independent tabular features creates severe multicollinearity. Time-series representations (1D CNNs, LSTMs, or temporal feature extractors like mean, slope, FFT coefficients) are scientifically superior to flat tabular models.

2. **Inter-Channel Cross-Talk**:
   - $F_x$ and $T_y$ show significant negative correlation ($r = -0.58$), as lateral forces applied at the robot gripper naturally induce pitch torques at the wrist load cell.
   - Similarly, $F_y$ and $T_x$ exhibit coupled orthogonal mechanics ($r = +0.52$).
   - $T_z$ (torsional yaw) remains largely decoupled from planar forces ($|r| < 0.15$).

---

## 3. Dataset B: Sensor Analysis & Domain Divergence

### 3.1 Wrist Wrench Domain Shifts
In `wrench_stats.json`, the baseline calibration reveals strong domain divergence between the two robot platforms:

$$\boldsymbol{\mu}_{\text{HSR}} = [-1.254, -0.786, -1.100, 0.033, -0.051, 0.018]$$
$$\boldsymbol{\sigma}_{\text{HSR}} = [1.681, 1.134, 2.204, 0.146, 0.151, 0.022]$$

$$\boldsymbol{\mu}_{\text{Kinova}} = [-0.088, +2.875, -2.568, +1.388, -0.056, -0.428]$$
$$\boldsymbol{\sigma}_{\text{Kinova}} = [2.279, 2.930, 3.439, 0.457, 0.353, 0.407]$$

- **Toyota HSR**: Hardware 6-axis load cell at wrist. Highly sensitive, low variance ($F$ std $\sim 1.1 - 2.2$ N; $T$ std $\sim 0.02 - 0.15$ Nm).
- **Kinova Gen3**: Torque-sensor-based inverse dynamics estimation of wrist wrench. Noticeably higher noise floor ($F$ std $\sim 2.3 - 3.4$ N; $T$ std $\sim 0.35 - 0.46$ Nm).
- **Critical Recommendation**: Any cross-robot model must normalize each robot's sensor channels independently using z-score standardization ($\frac{x - \mu}{\sigma}$) prior to feature extraction or inference.

---

## 4. Key Takeaways for Machine Learning Architecture

1. **Dimensional Scaling**: UCI signals are uncalibrated integer counts (spanning $[-3617, 1016]$), whereas Handover wrench is calibrated in Newtons (N) and Newton-meters (Nm) (spanning $[-20, 20]$).
2. **Frequency Discrepancy**: UCI samples at $\sim 47.6$ Hz ($15$ samples / $0.315$ s). Handover wrench is sampled at $\sim 100$ Hz (raw) and resampled to $30$ Hz to synchronize with video frames.
3. **Sensor Processing**: Simple statistical feature extraction (Mean, Std, Min, Max, Range, RMS, Energy, Skewness, Kurtosis, Peak-to-Peak) reduces the 90 raw UCI inputs into robust, physically interpretable low-dimensional representations while mitigating high temporal collinearity.
