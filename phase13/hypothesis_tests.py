"""Phase 13: pre-declared paired tests for Experiments H and I, with Holm-Bonferroni across this family.

This is a SEPARATE family from Phase 12 (reports/phase12_artifacts/hypothesis_tests.csv is not modified).
  H: for each UCI task and fixed classifier, extended_203 vs base_122 (resample independent overlap groups;
     statistic = mean over the 5 repeats of pooled macro F1)                                     -> 10 tests
  I: for each Phase 8A task, soft-voting ensemble vs the frozen served model on the test partition
     (resample test groups)                                                                       -> 6 tests
Same bootstrap (B = 5000, two-sided, +1 correction) as Phase 12.  Run:  python -m phase13.hypothesis_tests
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phase11.hypothesis_tests import ALPHA, B, holm, mf1, row  # noqa: E402

OUT = ROOT / 'reports' / 'phase13_artifacts'
rng = np.random.default_rng(20261203)


def _groups(grp):
    return {k: np.where(grp == k)[0] for k in np.unique(grp)}


def family_h(rows):
    pr = pd.read_csv(OUT / 'expH_feature_family_predictions.csv.gz', dtype={'y_true': str, 'y_pred': str})
    for (task, alg), g in pr.groupby(['task', 'algorithm']):
        labels = sorted(g.y_true.unique())
        def mat(fs):
            s = g[g.feature_set == fs]
            return np.stack([r.sort_values('record_id').y_pred.to_numpy() for _, r in s.groupby('repeat')])
        ref = g[(g.feature_set == 'base_122') & (g.repeat == 0)].sort_values('record_id')
        y, grp = ref.y_true.to_numpy(), ref.group.to_numpy()
        A, Bm = mat('extended_203'), mat('base_122'); idx = _groups(grp); ug = list(idx)
        est = np.mean([mf1(y, a, labels) for a in A]) - np.mean([mf1(y, b, labels) for b in Bm])
        draws = []
        for _ in range(B):
            i = np.concatenate([idx[ug[k]] for k in rng.integers(0, len(ug), len(ug))])
            draws.append(np.mean([mf1(y[i], a[i], labels) for a in A]) - np.mean([mf1(y[i], b[i], labels) for b in Bm]))
        rows.append(row(f'H-{task}-{alg}', 'RQ6 feature families', f'{task} ({alg} fixed): base_122 + spectral/difference/coupling/shape (203) vs base_122',
                        'extended_203', 'base_122', est, np.asarray(draws), 'overlap group', len(ug)))


def family_i(rows):
    p = pd.read_csv(OUT / 'expI_ensemble_test_predictions.csv.gz', dtype={'y_true': str, 'served_pred': str, 'ensemble_pred': str})
    for (d, t), g in p.groupby(['dataset_id', 'task'], sort=False):
        labels = sorted(g.y_true.unique()); y, a, b, grp = g.y_true.to_numpy(), g.ensemble_pred.to_numpy(), g.served_pred.to_numpy(), g.group.to_numpy()
        idx = _groups(grp); ug = list(idx)
        est = mf1(y, a, labels) - mf1(y, b, labels); draws = []
        for _ in range(B):
            i = np.concatenate([idx[ug[k]] for k in rng.integers(0, len(ug), len(ug))])
            draws.append(mf1(y[i], a[i], labels) - mf1(y[i], b[i], labels))
        rows.append(row(f'I-{t}', 'RQ7 ensembles', f'{d}:{t}: soft-voting top-3 validation candidates vs frozen served model (test)',
                        'ensemble', 'served', est, np.asarray(draws), 'test group', len(ug)))


def main() -> None:
    rows = []
    family_h(rows); print('H done', flush=True)
    family_i(rows); print('I done', flush=True)
    t = pd.DataFrame(rows); t['p_holm'] = holm(t.p_bootstrap.to_numpy()); t[f'significant_holm_{ALPHA}'] = t.p_holm < ALPHA
    t.to_csv(OUT / 'hypothesis_tests_phase13.csv', index=False)
    print(t[['test_id', 'estimate_a_minus_b', 'ci95_low', 'ci95_high', 'p_bootstrap', 'p_holm']].round(4).to_string())


if __name__ == '__main__':
    main()
