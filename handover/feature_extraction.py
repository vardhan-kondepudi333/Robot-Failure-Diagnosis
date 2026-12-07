"""Time-aware wrench features for Handover trials.

Wrench units are not stated in the datasheet, so every value is expressed in "wrench units"
(WU). Squared-signal integrals are signal statistics and are not physical energy.
"""
from __future__ import annotations

import numpy as np

CHANNELS = ('Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz')
MAGNITUDES = ('F_magnitude', 'T_magnitude')
UNIFORM_RATE_HZ = 100.0
N_WINDOWS = 3
MIN_DURATION_S = 0.5
CHANNEL_STATS = ('mean', 'std', 'min', 'max', 'rms', 'range', 'integrated_square', 'peak_abs', 'total_variation_rate',
                 'zero_crossing_rate', 'mean_crossing_rate', 'slope')
MAGNITUDE_STATS = ('mean', 'std', 'min', 'max', 'rms', 'range', 'integrated_square', 'total_variation_rate', 'slope')
WINDOW_NAMES = ('early', 'middle', 'late')
WINDOW_STATS = ('mean', 'std')


class HandoverInputError(ValueError):
    """Raised when a wrench recording cannot be used for feature extraction."""


def feature_names() -> list[str]:
    names = [f'{c}_{s}' for c in CHANNELS for s in CHANNEL_STATS]
    names += [f'{m}_{s}' for m in MAGNITUDES for s in MAGNITUDE_STATS]
    names += [f'{sig}_{w}_{s}' for sig in CHANNELS + MAGNITUDES for w in WINDOW_NAMES for s in WINDOW_STATS]
    return names


def validate_recording(wrench, timestamps) -> tuple[np.ndarray, np.ndarray]:
    """Return validated float arrays or raise HandoverInputError."""
    try:
        w, t = np.asarray(wrench, dtype=np.float64), np.asarray(timestamps, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise HandoverInputError('Wrench and timestamps must be numeric arrays.') from exc
    if w.ndim != 2 or w.shape[1] != 6:
        raise HandoverInputError(f'Wrench must have shape (P, 6), got {w.shape}.')
    if t.ndim != 1 or t.size != w.shape[0]:
        raise HandoverInputError(f'Expected {w.shape[0]} timestamps, got shape {t.shape}.')
    if not (np.isfinite(w).all() and np.isfinite(t).all()):
        raise HandoverInputError('Wrench or timestamps contain missing or non-finite values.')
    if t.size < 2 or (np.diff(t) < 0).any():
        raise HandoverInputError('Timestamps must contain at least 2 samples and never go backwards.')
    if t[-1] - t[0] < MIN_DURATION_S:
        raise HandoverInputError(f'Recording must last at least {MIN_DURATION_S} s.')
    return w, t


def resample_uniform(wrench: np.ndarray, timestamps: np.ndarray, rate_hz: float = UNIFORM_RATE_HZ) -> np.ndarray:
    """Linearly interpolate onto a uniform time grid. Repeated timestamps keep their first sample."""
    t, first = np.unique(timestamps, return_index=True)
    count = int(np.floor((t[-1] - t[0]) * rate_hz)) + 1
    grid = t[0] + np.arange(count) / rate_hz
    return np.column_stack([np.interp(grid, t, wrench[first, c]) for c in range(wrench.shape[1])])


def _sign_changes(x: np.ndarray) -> int:
    signs = np.sign(x)
    signs = signs[signs != 0]
    return int(np.sum(signs[1:] != signs[:-1])) if signs.size > 1 else 0


def _core(x: np.ndarray, dt: float) -> dict:
    duration = dt * (x.size - 1)
    t = np.arange(x.size) * dt
    t_c = t - t.mean()
    square = x ** 2
    return {
        'mean': x.mean(), 'std': x.std(), 'min': x.min(), 'max': x.max(), 'rms': np.sqrt(square.mean()), 'range': x.max() - x.min(),
        'integrated_square': dt * (square.sum() - 0.5 * (square[0] + square[-1])), 'peak_abs': np.abs(x).max(),
        'total_variation_rate': np.abs(np.diff(x)).sum() / duration, 'zero_crossing_rate': _sign_changes(x) / duration,
        'mean_crossing_rate': _sign_changes(x - x.mean()) / duration, 'slope': (t_c * x).sum() / (t_c ** 2).sum(),
    }


def extract_features(wrench, timestamps, rate_hz: float = UNIFORM_RATE_HZ) -> np.ndarray:
    """Extract the fixed-length feature vector for one recording."""
    w, t = validate_recording(wrench, timestamps)
    u = resample_uniform(w, t, rate_hz)
    dt = 1.0 / rate_hz
    signals = {c: u[:, i] for i, c in enumerate(CHANNELS)}
    signals['F_magnitude'] = np.linalg.norm(u[:, :3], axis=1)
    signals['T_magnitude'] = np.linalg.norm(u[:, 3:], axis=1)
    values = []
    for c in CHANNELS:
        stats = _core(signals[c], dt); values += [stats[s] for s in CHANNEL_STATS]
    for m in MAGNITUDES:
        stats = _core(signals[m], dt); values += [stats[s] for s in MAGNITUDE_STATS]
    for name in CHANNELS + MAGNITUDES:
        for part in np.array_split(signals[name], N_WINDOWS):
            values += [part.mean(), part.std()]
    return np.asarray(values, dtype=np.float64)
