"""Phase 13 Experiment H: do new hand-crafted feature families add information beyond the Phase 5 combined_122 set?

New families, computed from the same 15x6 uncalibrated force/torque count windows (no output is a physical quantity):
  * spectral_30  : per channel, rFFT magnitude-squared band fractions (low bins 1-2, mid 3-4, high 5-7),
                   spectral centroid (in bin units) and normalised spectral entropy            (6 x 5)
  * difference_18: per channel, max |first difference|, std and mean |second difference|      (6 x 3)
                   (second difference of sensor counts; NOT a calibrated jerk)
  * coupling_15  : Pearson correlation between every pair of channels within the window      (15)
  * shape_18     : per channel, normalised position of the absolute peak, crest factor
                   (max|x| / rms) and fraction of the sum of squares in the last third          (6 x 3)
Protocol: identical outer splits to Phase 5 (5 repeats x 5 StratifiedGroupKFold, overlap groups, seed 42 + repeat).
To isolate the representation effect the classifier is FIXED (no inner tuning, no feature selection):
  RF  = RandomForest(300 trees, balanced class weights), HGB = HistGradientBoosting(lr 0.1, depth 3, 200 iters).
Feature sets: base = combined_122; base + each family; extended = base + all four (203 features).
Frozen Phase 5 models and results are not touched. Run:  python -m phase13.feature_families
"""
from __future__ import annotations

import sys
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.nested_cross_validation import OUTER_SPLITS, grouped_splits  # noqa: E402
from feature_engineering.corrected_features import CHANNELS, extract_features, validate_matrices  # noqa: E402
from preprocessing.phase5_dataset import TASKS, load_task  # noqa: E402

OUT = ROOT / 'reports' / 'phase13_artifacts'
REPEATS, SEED = 5, 42
FAMILIES = ('spectral_30', 'difference_18', 'coupling_15', 'shape_18')


def spectral(m):
    p = np.abs(np.fft.rfft(m - m.mean(axis=1, keepdims=True), axis=1)) ** 2   # (n, 8, 6); bin 0 removed by centring
    p = p[:, 1:, :]; tot = p.sum(axis=1); ok = tot > 0; safe = np.where(ok, tot, 1.0)
    low, mid, high = p[:, 0:2].sum(1) / safe, p[:, 2:4].sum(1) / safe, p[:, 4:].sum(1) / safe
    bins = np.arange(1, p.shape[1] + 1)[None, :, None]
    centroid = (p * bins).sum(1) / safe
    q = p / safe[:, None, :]
    ent = -(np.where(q > 0, q * np.log(np.where(q > 0, q, 1)), 0)).sum(1) / np.log(p.shape[1])
    out = np.stack([low, mid, high, centroid, ent], axis=2) * ok[:, :, None]
    return out.reshape(len(m), -1)


def difference(m):
    d1 = np.diff(m, axis=1); d2 = np.diff(m, n=2, axis=1)
    return np.stack([np.abs(d1).max(1), d2.std(1), np.abs(d2).mean(1)], axis=2).reshape(len(m), -1)


def coupling(m):
    c = m - m.mean(axis=1, keepdims=True); s = np.sqrt((c ** 2).sum(1))
    cols = []
    for i, j in combinations(range(m.shape[2]), 2):
        den = s[:, i] * s[:, j]
        cols.append(np.divide((c[:, :, i] * c[:, :, j]).sum(1), den, out=np.zeros(len(m)), where=den > 0))
    return np.column_stack(cols)


def shape(m):
    a = np.abs(m); t = m.shape[1]
    pos = a.argmax(1) / (t - 1)
    rms = np.sqrt((m ** 2).mean(1)); crest = np.divide(a.max(1), rms, out=np.zeros_like(rms), where=rms > 0)
    sq = m ** 2; tot = sq.sum(1)
    late = np.divide(sq[:, 2 * t // 3:].sum(1), tot, out=np.zeros_like(tot), where=tot > 0)
    return np.stack([pos, crest, late], axis=2).reshape(len(m), -1)


FUNCS = {'spectral_30': spectral, 'difference_18': difference, 'coupling_15': coupling, 'shape_18': shape}


def family_names(family: str) -> list[str]:
    if family == 'spectral_30':
        return [f'{c}_{s}' for c in CHANNELS for s in ('band_low_frac', 'band_mid_frac', 'band_high_frac', 'spectral_centroid_bin', 'spectral_entropy')]
    if family == 'difference_18':
        return [f'{c}_{s}' for c in CHANNELS for s in ('max_abs_first_diff', 'second_diff_std', 'second_diff_mean_abs')]
    if family == 'coupling_15':
        return [f'corr_{CHANNELS[i]}_{CHANNELS[j]}' for i, j in combinations(range(6), 2)]
    if family == 'shape_18':
        return [f'{c}_{s}' for c in CHANNELS for s in ('peak_position', 'crest_factor', 'late_third_energy_frac')]
    raise ValueError(family)


def extract(matrices, family: str) -> np.ndarray:
    m = validate_matrices(matrices)
    return FUNCS[family](m)


def feature_sets(matrices) -> dict[str, np.ndarray]:
    base = extract_features(matrices, 'combined_122')
    fam = {f: extract(matrices, f) for f in FAMILIES}
    sets = {'base_122': base}
    for f in FAMILIES:
        sets[f'base+{f}'] = np.hstack([base, fam[f]])
    sets['extended_203'] = np.hstack([base] + [fam[f] for f in FAMILIES])
    return sets


def classifier(name: str, seed: int):
    if name == 'RF':
        return RandomForestClassifier(n_estimators=300, class_weight='balanced', random_state=seed, n_jobs=-1)
    return HistGradientBoostingClassifier(learning_rate=0.1, max_depth=3, max_iter=200, random_state=seed)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    preds = []
    for task in TASKS:
        data = load_task(task)
        y, groups = np.asarray(data.labels), data.groups('overlap')
        ids = np.asarray(data.record_ids)
        sets = feature_sets(data.matrices)
        for alg in ('RF', 'HGB'):
            for fs, X in sets.items():
                for repeat in range(REPEATS):
                    pred = np.empty(len(y), dtype=object)
                    for train, test in grouped_splits(y, groups, OUTER_SPLITS, SEED + repeat):
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore')
                            pred[test] = classifier(alg, SEED + repeat).fit(X[train], y[train]).predict(X[test])
                    preds.append(pd.DataFrame({'task': task, 'algorithm': alg, 'feature_set': fs, 'repeat': repeat,
                                               'record_id': ids, 'group': groups, 'y_true': y, 'y_pred': pred}))
            print(task, alg, 'done', flush=True)
    pr = pd.concat(preds, ignore_index=True)
    pr.to_csv(OUT / 'expH_feature_family_predictions.csv.gz', index=False)
    from phase11.hypothesis_tests import mf1
    rows = []
    for (task, alg, fs), g in pr.groupby(['task', 'algorithm', 'feature_set']):
        labels = sorted(g.y_true.unique())
        f = [mf1(s.y_true.to_numpy(), s.y_pred.to_numpy(), labels) for _, s in g.groupby('repeat')]
        rows.append({'task': task, 'algorithm': alg, 'feature_set': fs, 'n_features': 0, 'pooled_macro_f1_mean': float(np.mean(f)),
                     'sd_across_repeats': float(np.std(f))})
    s = pd.DataFrame(rows)
    nfeat = {'base_122': 122, 'extended_203': 203, **{f'base+{f}': 122 + int(f.split('_')[1]) for f in FAMILIES}}
    s['n_features'] = s.feature_set.map(nfeat)
    base = s[s.feature_set == 'base_122'].set_index(['task', 'algorithm']).pooled_macro_f1_mean
    s['difference_vs_base'] = s.apply(lambda r: r.pooled_macro_f1_mean - base.loc[(r.task, r.algorithm)], axis=1)
    p5 = pd.read_csv(ROOT / 'reports' / 'phase11_artifacts' / 'expB_uci_rocket_summary.csv').groupby('task').phase5_nested_macro_f1.first()
    s['phase5_nested_macro_f1'] = s.task.map(p5)
    s.to_csv(OUT / 'expH_feature_family_summary.csv', index=False)
    print(s.pivot_table(index=['task', 'algorithm'], columns='feature_set', values='pooled_macro_f1_mean').round(3).to_string())


if __name__ == '__main__':
    main()
