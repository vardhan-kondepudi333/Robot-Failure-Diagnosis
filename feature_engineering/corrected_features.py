"""Corrected, vectorised feature extraction for 15x6 force/torque windows.

All inputs are uncalibrated integer sensor counts. No output here is a physical
quantity in newtons, newton-metres, joules or newton-seconds.

Changes from the original extractor (see reports/feature_formula_audit.md):
  * zero crossings now count actual sign changes,
  * unbounded ratios are replaced with bounded fractions in [0, 1],
  * features implying calibrated physics are renamed.
"""
from __future__ import annotations

import numpy as np

CHANNELS = ('Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz')
N_TIMESTEPS = 15
N_CHANNELS = 6
STAT_SUFFIXES = ('mean', 'std', 'var', 'min', 'max', 'median', 'range', 'rms', 'p2p', 'skew',
                 'kurt', 'sum_squares', 'diff_mean', 'diff_std', 'max_abs')
PHYSICS_NAMES = (
    'F_resultant_max', 'F_resultant_mean', 'F_resultant_std',
    'T_resultant_max', 'T_resultant_mean', 'T_resultant_std',
    'F_resultant_sum_squares', 'T_resultant_sum_squares',
    'F_resultant_max_step_change', 'FxTy_minus_FyTx_sum',
    'axial_force_fraction', 'torsional_torque_fraction', 'lateral_force_mean',
)
REPRESENTATIONS = ('raw_90', 'statistical_90', 'physics_13', 'combined_122')

# Original name -> corrected name, for features whose name implied calibrated physics.
LEGACY_RENAMES = {
    'F_kinetic_energy': 'F_resultant_sum_squares',
    'T_rotational_energy': 'T_resultant_sum_squares',
    'peak_impact_magnitude': 'F_resultant_max_step_change',
    'cross_channel_moment_coupling': 'FxTy_minus_FyTx_sum',
    'vertical_force_dominance_ratio': 'axial_force_fraction',
    'torsional_torque_ratio': 'torsional_torque_fraction',
    **{f'{c}_energy': f'{c}_sum_squares' for c in CHANNELS},
}


def validate_matrices(matrices) -> np.ndarray:
    """Return an (N, 15, 6) float array or raise ValueError with a clear message."""
    arr = np.asarray(matrices, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3 or arr.shape[1:] != (N_TIMESTEPS, N_CHANNELS):
        raise ValueError(f'Expected shape (N, {N_TIMESTEPS}, {N_CHANNELS}), got {arr.shape}.')
    if not np.isfinite(arr).all():
        raise ValueError('Sensor matrix contains NaN or infinite values.')
    return arr


def raw_feature_names() -> list[str]:
    return [f'{c}_t{t}' for t in range(1, N_TIMESTEPS + 1) for c in CHANNELS]


def statistical_feature_names() -> list[str]:
    return [f'{c}_{s}' for c in CHANNELS for s in STAT_SUFFIXES]


def temporal_feature_names() -> list[str]:
    names = []
    for c in CHANNELS:
        names += [f'{c}_temporal_slope', f'{c}_early_late_delta', f'{c}_zero_crossings']
    return names + ['F_resultant_temporal_slope']


def feature_names(representation: str) -> list[str]:
    if representation == 'raw_90':
        return raw_feature_names()
    if representation == 'statistical_90':
        return statistical_feature_names()
    if representation == 'physics_13':
        return list(PHYSICS_NAMES)
    if representation == 'combined_122':
        return statistical_feature_names() + list(PHYSICS_NAMES) + temporal_feature_names()
    raise ValueError(f'Unknown representation {representation!r}; expected one of {REPRESENTATIONS}.')


def count_sign_changes(signal: np.ndarray) -> int:
    """Count sign changes in a 1D signal, ignoring zero-valued samples."""
    signs = np.sign(signal)
    signs = signs[signs != 0]
    return int(np.sum(signs[1:] != signs[:-1])) if signs.size > 1 else 0


def _statistical(m: np.ndarray) -> np.ndarray:
    n, t, c = m.shape
    mean = m.mean(axis=1)
    std = m.std(axis=1)
    var = m.var(axis=1)
    low, high = m.min(axis=1), m.max(axis=1)
    centred = m - mean[:, None, :]
    m2, m3, m4 = (centred ** 2).mean(axis=1), (centred ** 3).mean(axis=1), (centred ** 4).mean(axis=1)
    defined = std > 1e-8
    skew, kurt = np.zeros_like(m2), np.zeros_like(m2)
    skew[defined] = m3[defined] / m2[defined] ** 1.5
    kurt[defined] = m4[defined] / m2[defined] ** 2 - 3.0
    diff = np.diff(m, axis=1)
    stacked = np.stack([
        mean, std, var, low, high, np.median(m, axis=1), high - low,
        np.sqrt((m ** 2).mean(axis=1)), high - low, skew, kurt, (m ** 2).sum(axis=1),
        diff.mean(axis=1), diff.std(axis=1), np.abs(m).max(axis=1),
    ], axis=2)
    return stacked.reshape(n, c * len(STAT_SUFFIXES))


def _physics(m: np.ndarray) -> np.ndarray:
    fx, fy, fz, tx, ty, tz = (m[:, :, i] for i in range(N_CHANNELS))
    f_res = np.sqrt(fx ** 2 + fy ** 2 + fz ** 2)
    t_res = np.sqrt(tx ** 2 + ty ** 2 + tz ** 2)
    f_sq, t_sq = (f_res ** 2).sum(axis=1), (t_res ** 2).sum(axis=1)
    axial = np.divide((fz ** 2).sum(axis=1), f_sq, out=np.zeros(len(m)), where=f_sq > 0)
    torsion = np.divide((tz ** 2).sum(axis=1), t_sq, out=np.zeros(len(m)), where=t_sq > 0)
    return np.column_stack([
        f_res.max(axis=1), f_res.mean(axis=1), f_res.std(axis=1),
        t_res.max(axis=1), t_res.mean(axis=1), t_res.std(axis=1),
        f_sq, t_sq, np.abs(np.diff(f_res, axis=1)).max(axis=1),
        (fx * ty - fy * tx).sum(axis=1), axial, torsion,
        np.sqrt(fx ** 2 + fy ** 2).mean(axis=1),
    ])


def _temporal(m: np.ndarray) -> np.ndarray:
    t = np.arange(N_TIMESTEPS, dtype=np.float64)
    t_c = t - t.mean()
    denom = (t_c ** 2).sum()
    slope = (m * t_c[None, :, None]).sum(axis=1) / denom
    delta = m[:, 10:, :].mean(axis=1) - m[:, :5, :].mean(axis=1)
    crossings = np.array([[count_sign_changes(r[:, c]) for c in range(N_CHANNELS)] for r in m], dtype=np.float64)
    per_channel = np.stack([slope, delta, crossings], axis=2).reshape(len(m), N_CHANNELS * 3)
    f_res = np.sqrt((m[:, :, :3] ** 2).sum(axis=2))
    return np.column_stack([per_channel, (f_res * t_c).sum(axis=1) / denom])


def extract_features(matrices, representation: str = 'combined_122') -> np.ndarray:
    """Extract one feature representation from (N, 15, 6) sensor windows."""
    m = validate_matrices(matrices)
    if representation == 'raw_90':
        return m.reshape(len(m), N_TIMESTEPS * N_CHANNELS)
    if representation == 'statistical_90':
        return _statistical(m)
    if representation == 'physics_13':
        return _physics(m)
    if representation == 'combined_122':
        return np.hstack([_statistical(m), _physics(m), _temporal(m)])
    raise ValueError(f'Unknown representation {representation!r}; expected one of {REPRESENTATIONS}.')
