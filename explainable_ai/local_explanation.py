"""Model-agnostic local explanation by occlusion against the task's normal median.

An effect is the drop in the predicted class's score when one feature is replaced by its
normal-class median. It describes how this fitted model responds to the input. It does
not show that a sensor or feature caused a failure.
"""
from __future__ import annotations

import numpy as np

CHANNELS = ('Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz')


def feature_channels(name: str) -> list[str]:
    """Map a feature name to the sensor channels it is computed from."""
    prefix = name.split('_')[0]
    if prefix in CHANNELS:
        return [prefix]
    if name.startswith('F_resultant') or name == 'axial_force_fraction':
        return ['Fx', 'Fy', 'Fz']
    if name.startswith('T_resultant') or name == 'torsional_torque_fraction':
        return ['Tx', 'Ty', 'Tz']
    if name == 'lateral_force_mean':
        return ['Fx', 'Fy']
    if name == 'FxTy_minus_FyTx_sum':
        return ['Fx', 'Fy', 'Tx', 'Ty']
    return []


def occlusion_explanation(score_fn, x: np.ndarray, names: list[str], reference: np.ndarray,
                          class_index: int, top_k: int = 6) -> list[dict]:
    """Rank features by the effect of replacing each with its normal-class median."""
    x = np.asarray(x, dtype=np.float64).ravel()
    base = float(score_fn(x[None, :])[0, class_index])
    occluded = np.repeat(x[None, :], len(x), axis=0)
    occluded[np.arange(len(x)), np.arange(len(x))] = reference
    effects = base - score_fn(occluded)[:, class_index]
    order = np.argsort(-np.abs(effects))[:top_k]
    return [{'feature': names[i], 'sensor_channels': feature_channels(names[i]), 'value': float(x[i]),
             'normal_median': float(reference[i]), 'effect_on_predicted_class_score': float(effects[i])} for i in order]
