"""Audit all 122 engineered features against an independent pure-Python recalculation.

Run:  python -m feature_engineering.feature_audit
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from feature_engineering.corrected_features import CHANNELS, LEGACY_RENAMES, extract_features, feature_names
from preprocessing.phase5_dataset import PROCESSED_DIR, ROOT, TASKS, load_task

ARTIFACTS = ROOT / 'reports' / 'phase5_artifacts'
STAT_INFO = {
    'mean': ('sum(x)/15', 'counts'), 'std': ('sqrt(sum((x-mean)^2)/15), population form', 'counts'),
    'var': ('sum((x-mean)^2)/15', 'counts^2'), 'min': ('min(x)', 'counts'), 'max': ('max(x)', 'counts'),
    'median': ('8th ordered sample', 'counts'), 'range': ('max(x)-min(x)', 'counts'), 'rms': ('sqrt(sum(x^2)/15)', 'counts'),
    'p2p': ('max(x)-min(x); identical to range', 'counts'), 'skew': ('m3/m2^1.5, 0 if std<=1e-8', 'dimensionless'),
    'kurt': ('m4/m2^2-3, 0 if std<=1e-8', 'dimensionless'), 'sum_squares': ('sum(x^2)', 'counts^2'),
    'diff_mean': ('mean(x[t+1]-x[t]) = (x15-x1)/14', 'counts/sample'), 'diff_std': ('population std of x[t+1]-x[t]', 'counts/sample'),
    'max_abs': ('max(|x|)', 'counts'),
}
PHYSICS_INFO = {
    'F_resultant_max': ('max_t sqrt(Fx^2+Fy^2+Fz^2)', 'counts'), 'F_resultant_mean': ('mean_t sqrt(Fx^2+Fy^2+Fz^2)', 'counts'),
    'F_resultant_std': ('population std_t sqrt(Fx^2+Fy^2+Fz^2)', 'counts'), 'T_resultant_max': ('max_t sqrt(Tx^2+Ty^2+Tz^2)', 'counts'),
    'T_resultant_mean': ('mean_t sqrt(Tx^2+Ty^2+Tz^2)', 'counts'), 'T_resultant_std': ('population std_t sqrt(Tx^2+Ty^2+Tz^2)', 'counts'),
    'F_resultant_sum_squares': ('sum_t (Fx^2+Fy^2+Fz^2); signal energy in the DSP sense only', 'counts^2'),
    'T_resultant_sum_squares': ('sum_t (Tx^2+Ty^2+Tz^2); signal energy in the DSP sense only', 'counts^2'),
    'F_resultant_max_step_change': ('max_t |Fres[t+1]-Fres[t]|', 'counts/sample'),
    'FxTy_minus_FyTx_sum': ('sum_t (Fx*Ty-Fy*Tx); z-component of F x T, not power', 'counts^2'),
    'axial_force_fraction': ('sum(Fz^2)/sum(Fx^2+Fy^2+Fz^2), 0 if denominator is 0', 'dimensionless [0,1]'),
    'torsional_torque_fraction': ('sum(Tz^2)/sum(Tx^2+Ty^2+Tz^2), 0 if denominator is 0', 'dimensionless [0,1]'),
    'lateral_force_mean': ('mean_t sqrt(Fx^2+Fy^2)', 'counts'),
}


def _mean(v): return sum(v) / len(v)


def _independent_stats(x: list[float]) -> list[float]:
    n = len(x); mu = _mean(x); m2 = sum((a - mu) ** 2 for a in x) / n
    m3 = sum((a - mu) ** 3 for a in x) / n; m4 = sum((a - mu) ** 4 for a in x) / n
    sd = math.sqrt(m2); d = [b - a for a, b in zip(x, x[1:])]; dm = _mean(d)
    return [mu, sd, m2, min(x), max(x), sorted(x)[n // 2], max(x) - min(x), math.sqrt(sum(a * a for a in x) / n), max(x) - min(x),
            m3 / m2 ** 1.5 if sd > 1e-8 else 0.0, m4 / m2 ** 2 - 3 if sd > 1e-8 else 0.0, sum(a * a for a in x), dm,
            math.sqrt(sum((a - dm) ** 2 for a in d) / len(d)), max(abs(a) for a in x)]


def _slope(y: list[float]) -> float:
    t = list(range(len(y))); tb, yb = _mean(t), _mean(y)
    return sum((a - tb) * (b - yb) for a, b in zip(t, y)) / sum((a - tb) ** 2 for a in t)


def _crossings(x: list[float]) -> int:
    s = [1 if a > 0 else -1 for a in x if a != 0]
    return sum(1 for a, b in zip(s, s[1:]) if a != b)


def independent_record(matrix: np.ndarray) -> list[float]:
    rows = matrix.astype(float).tolist()
    ch = [[r[c] for r in rows] for c in range(6)]
    out = []
    for c in ch:
        out += _independent_stats(c)
    fx, fy, fz, tx, ty, tz = ch
    fr = [math.sqrt(a * a + b * b + c * c) for a, b, c in zip(fx, fy, fz)]
    tr = [math.sqrt(a * a + b * b + c * c) for a, b, c in zip(tx, ty, tz)]
    def pstd(v):
        m = _mean(v); return math.sqrt(sum((a - m) ** 2 for a in v) / len(v))
    fsq, tsq = sum(a * a for a in fr), sum(a * a for a in tr)
    out += [max(fr), _mean(fr), pstd(fr), max(tr), _mean(tr), pstd(tr), fsq, tsq, max(abs(b - a) for a, b in zip(fr, fr[1:])),
            sum(a * d - b * c for a, b, c, d in zip(fx, fy, tx, ty)), sum(a * a for a in fz) / fsq if fsq else 0.0,
            sum(a * a for a in tz) / tsq if tsq else 0.0, _mean([math.sqrt(a * a + b * b) for a, b in zip(fx, fy)])]
    for c in ch:
        out += [_slope(c), _mean(c[10:]) - _mean(c[:5]), _crossings(c)]
    return out + [_slope(fr)]


def describe(name: str) -> tuple[str, str, str]:
    if name in PHYSICS_INFO:
        return ('Signal magnitude', *PHYSICS_INFO[name])
    channel, suffix = name.split('_', 1)
    if suffix in STAT_INFO:
        return ('Statistical', *STAT_INFO[suffix])
    if name == 'F_resultant_temporal_slope':
        return ('Temporal', 'least-squares slope of Fres against sample index', 'counts/sample')
    return ('Temporal', {'temporal_slope': 'least-squares slope against sample index', 'early_late_delta': 'mean(x11..x15)-mean(x1..x5)',
                         'zero_crossings': 'sign changes, zero-valued samples skipped'}[suffix],
            {'temporal_slope': 'counts/sample', 'early_late_delta': 'counts', 'zero_crossings': 'count'}[suffix])


def run_audit() -> pd.DataFrame:
    names = feature_names('combined_122')
    reverse = {v: k for k, v in LEGACY_RENAMES.items()}
    production, independent, legacy, by_task = [], [], [], {}
    for task in TASKS:
        d = load_task(task)
        X = extract_features(d.matrices, 'combined_122')
        production.append(X); by_task[task] = X
        independent.append(np.array([independent_record(m) for m in d.matrices]))
        legacy.append(np.load(PROCESSED_DIR / task.lower() / 'features_combined.npy'))
    P, I, L = map(np.vstack, (production, independent, legacy))
    unique = pd.DataFrame(P).drop_duplicates().index.to_numpy()
    U = P[unique]
    corr = np.corrcoef(np.where(U.std(axis=0)[:, None] > 0, U.T, U.T + 1e-9))
    rows = []
    for j, name in enumerate(names):
        family, formula, units = describe(name)
        v = P[:, j]; med = np.median(np.abs(v))
        partners = [names[k] for k in range(len(names)) if k != j and abs(corr[j, k]) > 0.999]
        const_tasks = [t for t, X in by_task.items() if X[:, j].std() == 0]
        changed = np.mean(~np.isclose(L[:, j], v, rtol=1e-9, atol=1e-9))
        ratio = float(np.abs(v).max() / med) if med > 0 else float('inf')
        rows.append({
            'feature': name, 'family': family, 'formula': formula, 'units': units,
            'legacy_name': reverse.get(name, name), 'renamed_from_legacy': name in reverse,
            'max_abs_difference_vs_independent': float(np.abs(v - I[:, j]).max()),
            'formula_verified': bool(np.allclose(v, I[:, j], rtol=1e-9, atol=1e-7)),
            'share_of_records_changed_from_legacy': float(changed),
            'nan_count': int(np.isnan(v).sum()), 'inf_count': int(np.isinf(v).sum()),
            'constant_in_tasks': ';'.join(const_tasks), 'distinct_values': int(len(np.unique(v))),
            'max_abs_over_median_abs': ratio, 'heavy_tailed_flag': bool(ratio > 100),
            'highly_redundant_with': ';'.join(partners),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    audit = run_audit()
    audit.to_csv(ARTIFACTS / 'feature_formula_audit.csv', index=False)
    print('features', len(audit), 'verified', int(audit.formula_verified.sum()), 'changed from legacy', int((audit.share_of_records_changed_from_legacy > 0).sum()))
    print(audit[audit.share_of_records_changed_from_legacy > 0][['feature', 'share_of_records_changed_from_legacy']].to_string())
    print('constant:', audit[audit.constant_in_tasks != ''][['feature', 'constant_in_tasks']].to_string())
    print('heavy tailed:', int(audit.heavy_tailed_flag.sum()), 'redundant:', int((audit.highly_redundant_with != '').sum()))


if __name__ == '__main__':
    main()
