# Feature Formula Audit

## Result

All 122 of 122 features match an independent pure-Python recalculation on every record. No feature contains NaN or infinite values.

The inputs are uncalibrated integer sensor counts. The UCI documentation gives no calibration, payload mass, velocity or lever-arm data, so no feature here is a force in newtons, a torque in newton-metres, kinetic energy, work, power or physical impulse.

## Defects corrected

1. **Zero crossings:** the original code counted transitions between zero and non-zero samples, not sign changes.
2. **Unbounded ratios:** `vertical_force_dominance_ratio` and `torsional_torque_ratio` used a small constant in the denominator and could become extremely large. They are replaced by fractions bounded between 0 and 1.
3. **Misleading names:** names implying calibrated physics were replaced.

| Feature | Share of records whose value changed |
|---|---|
| axial_force_fraction | 1.000 |
| torsional_torque_fraction | 0.996 |
| Fx_zero_crossings | 0.818 |
| Fy_zero_crossings | 0.835 |
| Fz_zero_crossings | 0.403 |
| Tx_zero_crossings | 0.744 |
| Ty_zero_crossings | 0.659 |
| Tz_zero_crossings | 0.664 |

## Renamed features

| Original name | Corrected name | Units |
|---|---|---|
| Fx_energy | Fx_sum_squares | counts^2 |
| Fy_energy | Fy_sum_squares | counts^2 |
| Fz_energy | Fz_sum_squares | counts^2 |
| Tx_energy | Tx_sum_squares | counts^2 |
| Ty_energy | Ty_sum_squares | counts^2 |
| Tz_energy | Tz_sum_squares | counts^2 |
| F_kinetic_energy | F_resultant_sum_squares | counts^2 |
| T_rotational_energy | T_resultant_sum_squares | counts^2 |
| peak_impact_magnitude | F_resultant_max_step_change | counts/sample |
| cross_channel_moment_coupling | FxTy_minus_FyTx_sum | counts^2 |
| vertical_force_dominance_ratio | axial_force_fraction | dimensionless [0,1] |
| torsional_torque_ratio | torsional_torque_fraction | dimensionless [0,1] |

## Formula review

- **Resultant force and torque:** the Euclidean norms are correct, in counts.
- **Energy features:** these are sums of squared counts, which is signal energy in the signal-processing sense only.
- **Temporal slopes:** ordinary least-squares slopes are correct, in counts per sample. The UCI files state a 315 ms window, but slopes are not converted to seconds.
- **Cross-channel coupling:** `Fx*Ty - Fy*Tx` is correctly computed as the z-component of the cross product of the force and torque vectors. It is not mechanical power.
- **Statistical moments:** standard deviation uses the population form. Skewness and excess kurtosis use biased moment estimators and return 0 for a constant signal.

## Constant, unstable and redundant features

| Feature | Constant in tasks |
|---|---|
| Fz_zero_crossings | LP2;LP3 |

26 features are heavy-tailed, meaning their largest absolute value exceeds 100 times the median absolute value. They are retained and standardised inside each training fold.

| Feature | Correlation above 0.999 with |
|---|---|
| Fx_range | Fx_p2p |
| Fx_p2p | Fx_range |
| Fy_range | Fy_p2p |
| Fy_p2p | Fy_range |
| Fz_std | F_resultant_std |
| Fz_range | Fz_p2p |
| Fz_p2p | Fz_range |
| Fz_sum_squares | F_resultant_sum_squares |
| Fz_max_abs | F_resultant_max |
| Tx_range | Tx_p2p |
| Tx_p2p | Tx_range |
| Ty_range | Ty_p2p |
| Ty_p2p | Ty_range |
| Tz_range | Tz_p2p |
| Tz_p2p | Tz_range |
| F_resultant_max | Fz_max_abs |
| F_resultant_std | Fz_std |
| F_resultant_sum_squares | Fz_sum_squares |

Redundant features are retained so the four original representations stay comparable. Correlated features share importance, which lowers each one's permutation importance.

## Complete feature list

| Feature | Family | Formula | Units | Verified |
|---|---|---|---|---|
| Fx_mean | Statistical | sum(x)/15 | counts | Yes |
| Fx_std | Statistical | sqrt(sum((x-mean)^2)/15), population form | counts | Yes |
| Fx_var | Statistical | sum((x-mean)^2)/15 | counts^2 | Yes |
| Fx_min | Statistical | min(x) | counts | Yes |
| Fx_max | Statistical | max(x) | counts | Yes |
| Fx_median | Statistical | 8th ordered sample | counts | Yes |
| Fx_range | Statistical | max(x)-min(x) | counts | Yes |
| Fx_rms | Statistical | sqrt(sum(x^2)/15) | counts | Yes |
| Fx_p2p | Statistical | max(x)-min(x); identical to range | counts | Yes |
| Fx_skew | Statistical | m3/m2^1.5, 0 if std<=1e-8 | dimensionless | Yes |
| Fx_kurt | Statistical | m4/m2^2-3, 0 if std<=1e-8 | dimensionless | Yes |
| Fx_sum_squares | Statistical | sum(x^2) | counts^2 | Yes |
| Fx_diff_mean | Statistical | mean(x[t+1]-x[t]) = (x15-x1)/14 | counts/sample | Yes |
| Fx_diff_std | Statistical | population std of x[t+1]-x[t] | counts/sample | Yes |
| Fx_max_abs | Statistical | max(/x/) | counts | Yes |
| Fy_mean | Statistical | sum(x)/15 | counts | Yes |
| Fy_std | Statistical | sqrt(sum((x-mean)^2)/15), population form | counts | Yes |
| Fy_var | Statistical | sum((x-mean)^2)/15 | counts^2 | Yes |
| Fy_min | Statistical | min(x) | counts | Yes |
| Fy_max | Statistical | max(x) | counts | Yes |
| Fy_median | Statistical | 8th ordered sample | counts | Yes |
| Fy_range | Statistical | max(x)-min(x) | counts | Yes |
| Fy_rms | Statistical | sqrt(sum(x^2)/15) | counts | Yes |
| Fy_p2p | Statistical | max(x)-min(x); identical to range | counts | Yes |
| Fy_skew | Statistical | m3/m2^1.5, 0 if std<=1e-8 | dimensionless | Yes |
| Fy_kurt | Statistical | m4/m2^2-3, 0 if std<=1e-8 | dimensionless | Yes |
| Fy_sum_squares | Statistical | sum(x^2) | counts^2 | Yes |
| Fy_diff_mean | Statistical | mean(x[t+1]-x[t]) = (x15-x1)/14 | counts/sample | Yes |
| Fy_diff_std | Statistical | population std of x[t+1]-x[t] | counts/sample | Yes |
| Fy_max_abs | Statistical | max(/x/) | counts | Yes |
| Fz_mean | Statistical | sum(x)/15 | counts | Yes |
| Fz_std | Statistical | sqrt(sum((x-mean)^2)/15), population form | counts | Yes |
| Fz_var | Statistical | sum((x-mean)^2)/15 | counts^2 | Yes |
| Fz_min | Statistical | min(x) | counts | Yes |
| Fz_max | Statistical | max(x) | counts | Yes |
| Fz_median | Statistical | 8th ordered sample | counts | Yes |
| Fz_range | Statistical | max(x)-min(x) | counts | Yes |
| Fz_rms | Statistical | sqrt(sum(x^2)/15) | counts | Yes |
| Fz_p2p | Statistical | max(x)-min(x); identical to range | counts | Yes |
| Fz_skew | Statistical | m3/m2^1.5, 0 if std<=1e-8 | dimensionless | Yes |
| Fz_kurt | Statistical | m4/m2^2-3, 0 if std<=1e-8 | dimensionless | Yes |
| Fz_sum_squares | Statistical | sum(x^2) | counts^2 | Yes |
| Fz_diff_mean | Statistical | mean(x[t+1]-x[t]) = (x15-x1)/14 | counts/sample | Yes |
| Fz_diff_std | Statistical | population std of x[t+1]-x[t] | counts/sample | Yes |
| Fz_max_abs | Statistical | max(/x/) | counts | Yes |
| Tx_mean | Statistical | sum(x)/15 | counts | Yes |
| Tx_std | Statistical | sqrt(sum((x-mean)^2)/15), population form | counts | Yes |
| Tx_var | Statistical | sum((x-mean)^2)/15 | counts^2 | Yes |
| Tx_min | Statistical | min(x) | counts | Yes |
| Tx_max | Statistical | max(x) | counts | Yes |
| Tx_median | Statistical | 8th ordered sample | counts | Yes |
| Tx_range | Statistical | max(x)-min(x) | counts | Yes |
| Tx_rms | Statistical | sqrt(sum(x^2)/15) | counts | Yes |
| Tx_p2p | Statistical | max(x)-min(x); identical to range | counts | Yes |
| Tx_skew | Statistical | m3/m2^1.5, 0 if std<=1e-8 | dimensionless | Yes |
| Tx_kurt | Statistical | m4/m2^2-3, 0 if std<=1e-8 | dimensionless | Yes |
| Tx_sum_squares | Statistical | sum(x^2) | counts^2 | Yes |
| Tx_diff_mean | Statistical | mean(x[t+1]-x[t]) = (x15-x1)/14 | counts/sample | Yes |
| Tx_diff_std | Statistical | population std of x[t+1]-x[t] | counts/sample | Yes |
| Tx_max_abs | Statistical | max(/x/) | counts | Yes |
| Ty_mean | Statistical | sum(x)/15 | counts | Yes |
| Ty_std | Statistical | sqrt(sum((x-mean)^2)/15), population form | counts | Yes |
| Ty_var | Statistical | sum((x-mean)^2)/15 | counts^2 | Yes |
| Ty_min | Statistical | min(x) | counts | Yes |
| Ty_max | Statistical | max(x) | counts | Yes |
| Ty_median | Statistical | 8th ordered sample | counts | Yes |
| Ty_range | Statistical | max(x)-min(x) | counts | Yes |
| Ty_rms | Statistical | sqrt(sum(x^2)/15) | counts | Yes |
| Ty_p2p | Statistical | max(x)-min(x); identical to range | counts | Yes |
| Ty_skew | Statistical | m3/m2^1.5, 0 if std<=1e-8 | dimensionless | Yes |
| Ty_kurt | Statistical | m4/m2^2-3, 0 if std<=1e-8 | dimensionless | Yes |
| Ty_sum_squares | Statistical | sum(x^2) | counts^2 | Yes |
| Ty_diff_mean | Statistical | mean(x[t+1]-x[t]) = (x15-x1)/14 | counts/sample | Yes |
| Ty_diff_std | Statistical | population std of x[t+1]-x[t] | counts/sample | Yes |
| Ty_max_abs | Statistical | max(/x/) | counts | Yes |
| Tz_mean | Statistical | sum(x)/15 | counts | Yes |
| Tz_std | Statistical | sqrt(sum((x-mean)^2)/15), population form | counts | Yes |
| Tz_var | Statistical | sum((x-mean)^2)/15 | counts^2 | Yes |
| Tz_min | Statistical | min(x) | counts | Yes |
| Tz_max | Statistical | max(x) | counts | Yes |
| Tz_median | Statistical | 8th ordered sample | counts | Yes |
| Tz_range | Statistical | max(x)-min(x) | counts | Yes |
| Tz_rms | Statistical | sqrt(sum(x^2)/15) | counts | Yes |
| Tz_p2p | Statistical | max(x)-min(x); identical to range | counts | Yes |
| Tz_skew | Statistical | m3/m2^1.5, 0 if std<=1e-8 | dimensionless | Yes |
| Tz_kurt | Statistical | m4/m2^2-3, 0 if std<=1e-8 | dimensionless | Yes |
| Tz_sum_squares | Statistical | sum(x^2) | counts^2 | Yes |
| Tz_diff_mean | Statistical | mean(x[t+1]-x[t]) = (x15-x1)/14 | counts/sample | Yes |
| Tz_diff_std | Statistical | population std of x[t+1]-x[t] | counts/sample | Yes |
| Tz_max_abs | Statistical | max(/x/) | counts | Yes |
| F_resultant_max | Signal magnitude | max_t sqrt(Fx^2+Fy^2+Fz^2) | counts | Yes |
| F_resultant_mean | Signal magnitude | mean_t sqrt(Fx^2+Fy^2+Fz^2) | counts | Yes |
| F_resultant_std | Signal magnitude | population std_t sqrt(Fx^2+Fy^2+Fz^2) | counts | Yes |
| T_resultant_max | Signal magnitude | max_t sqrt(Tx^2+Ty^2+Tz^2) | counts | Yes |
| T_resultant_mean | Signal magnitude | mean_t sqrt(Tx^2+Ty^2+Tz^2) | counts | Yes |
| T_resultant_std | Signal magnitude | population std_t sqrt(Tx^2+Ty^2+Tz^2) | counts | Yes |
| F_resultant_sum_squares | Signal magnitude | sum_t (Fx^2+Fy^2+Fz^2); signal energy in the DSP sense only | counts^2 | Yes |
| T_resultant_sum_squares | Signal magnitude | sum_t (Tx^2+Ty^2+Tz^2); signal energy in the DSP sense only | counts^2 | Yes |
| F_resultant_max_step_change | Signal magnitude | max_t /Fres[t+1]-Fres[t]/ | counts/sample | Yes |
| FxTy_minus_FyTx_sum | Signal magnitude | sum_t (Fx*Ty-Fy*Tx); z-component of F x T, not power | counts^2 | Yes |
| axial_force_fraction | Signal magnitude | sum(Fz^2)/sum(Fx^2+Fy^2+Fz^2), 0 if denominator is 0 | dimensionless [0,1] | Yes |
| torsional_torque_fraction | Signal magnitude | sum(Tz^2)/sum(Tx^2+Ty^2+Tz^2), 0 if denominator is 0 | dimensionless [0,1] | Yes |
| lateral_force_mean | Signal magnitude | mean_t sqrt(Fx^2+Fy^2) | counts | Yes |
| Fx_temporal_slope | Temporal | least-squares slope against sample index | counts/sample | Yes |
| Fx_early_late_delta | Temporal | mean(x11..x15)-mean(x1..x5) | counts | Yes |
| Fx_zero_crossings | Temporal | sign changes, zero-valued samples skipped | count | Yes |
| Fy_temporal_slope | Temporal | least-squares slope against sample index | counts/sample | Yes |
| Fy_early_late_delta | Temporal | mean(x11..x15)-mean(x1..x5) | counts | Yes |
| Fy_zero_crossings | Temporal | sign changes, zero-valued samples skipped | count | Yes |
| Fz_temporal_slope | Temporal | least-squares slope against sample index | counts/sample | Yes |
| Fz_early_late_delta | Temporal | mean(x11..x15)-mean(x1..x5) | counts | Yes |
| Fz_zero_crossings | Temporal | sign changes, zero-valued samples skipped | count | Yes |
| Tx_temporal_slope | Temporal | least-squares slope against sample index | counts/sample | Yes |
| Tx_early_late_delta | Temporal | mean(x11..x15)-mean(x1..x5) | counts | Yes |
| Tx_zero_crossings | Temporal | sign changes, zero-valued samples skipped | count | Yes |
| Ty_temporal_slope | Temporal | least-squares slope against sample index | counts/sample | Yes |
| Ty_early_late_delta | Temporal | mean(x11..x15)-mean(x1..x5) | counts | Yes |
| Ty_zero_crossings | Temporal | sign changes, zero-valued samples skipped | count | Yes |
| Tz_temporal_slope | Temporal | least-squares slope against sample index | counts/sample | Yes |
| Tz_early_late_delta | Temporal | mean(x11..x15)-mean(x1..x5) | counts | Yes |
| Tz_zero_crossings | Temporal | sign changes, zero-valued samples skipped | count | Yes |
| F_resultant_temporal_slope | Temporal | least-squares slope of Fres against sample index | counts/sample | Yes |
