"""Phase 11 Experiment B: raw time-series models (MiniRocket, MultiRocket) vs the Phase 5 feature-based nested CV on UCI LP1-LP5.

Same outer protocol as Phase 5: 5 repeats x 5 outer folds, StratifiedGroupKFold with overlap groups, seed 42 + repeat.
The convolutional transform has no tuned hyperparameters; the ridge penalty is chosen by RidgeClassifierCV inside each
outer-training set only. Predictions are pooled per repeat and compared with the Phase 5 nested auto-selected
predictions on the same records (paired bootstrap over independent groups).
Run:  python -m phase11.uci_minirocket
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.nested_cross_validation import OUTER_SPLITS, grouped_splits  # noqa: E402
from preprocessing.phase5_dataset import TASKS, load_task  # noqa: E402

OUT = ROOT / 'reports' / 'phase11_artifacts'
P5 = ROOT / 'reports' / 'phase5_artifacts' / 'nested_overlap'
REPEATS, SEED, BOOT = 5, 42, 2000


def transformer(name: str, seed: int):
    from aeon.transformations.collection.convolution_based import MiniRocket, MultiRocket
    return MiniRocket(random_state=seed) if name == 'MiniRocket' else MultiRocket(random_state=seed)


def pooled_f1(y, p, labels) -> float:
    return float(f1_score(y, p, labels=labels, average='macro', zero_division=0))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, preds = [], []
    for task in TASKS:
        data = load_task(task)
        X = np.transpose(np.asarray(data.matrices, dtype=float), (0, 2, 1))  # (n, channels=6, length=15)
        y, groups = np.asarray(data.labels), data.groups('overlap')
        ids = np.asarray(data.record_ids) if hasattr(data, 'record_ids') else None
        for model in ('MiniRocket', 'MultiRocket'):
            for repeat in range(REPEATS):
                pred = np.empty(len(y), dtype=object)
                for train, test in grouped_splits(y, groups, OUTER_SPLITS, SEED + repeat):
                    tr = transformer(model, SEED + repeat)
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        Ztr = tr.fit_transform(X[train]); Zte = tr.transform(X[test])
                    clf = make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))).fit(Ztr, y[train])
                    pred[test] = clf.predict(Zte)
                preds.append(pd.DataFrame({'task': task, 'model': model, 'repeat': repeat, 'record_id': ids, 'group': groups, 'y_true': y, 'y_pred': pred}))
            print(task, model, 'done', flush=True)
    pr = pd.concat(preds, ignore_index=True); pr.to_csv(OUT / 'expB_uci_rocket_predictions.csv.gz', index=False)
    rng = np.random.default_rng(SEED); summ = []
    for task in TASKS:
        base = pd.read_csv(P5 / f'{task}_predictions.csv.gz'); base = base[base.family_algorithm == 'AUTO']
        labels = sorted(base.y_true.unique())
        bmat = {r: g.set_index('record_id').y_pred for r, g in base.groupby('repeat')}
        recs = base[base.repeat == 0].record_id.to_numpy(); ytrue = base[base.repeat == 0].set_index('record_id').y_true.loc[recs].to_numpy()
        grp = base[base.repeat == 0].set_index('record_id').group.loc[recs].to_numpy(); ug = np.unique(grp)
        B = np.stack([bmat[r].loc[recs].to_numpy() for r in sorted(bmat)])
        base_f1 = [pooled_f1(ytrue, b, labels) for b in B]
        for model in ('MiniRocket', 'MultiRocket'):
            g = pr[(pr.task == task) & (pr.model == model)]
            M = np.stack([s.set_index('record_id').y_pred.loc[recs].to_numpy() for _, s in g.groupby('repeat')])
            f1s = [pooled_f1(ytrue, m, labels) for m in M]
            draws = []
            idx_by_g = {k: np.where(grp == k)[0] for k in ug}
            for _ in range(BOOT):
                i = np.concatenate([idx_by_g[k] for k in rng.choice(ug, len(ug), replace=True)])
                draws.append(np.mean([pooled_f1(ytrue[i], m[i], labels) for m in M]) - np.mean([pooled_f1(ytrue[i], b[i], labels) for b in B]))
            summ.append({'task': task, 'model': model, 'records': len(recs), 'groups': len(ug), 'pooled_macro_f1_mean': float(np.mean(f1s)),
                         'sd_across_repeats': float(np.std(f1s)), 'phase5_nested_macro_f1': float(np.mean(base_f1)),
                         'difference_vs_phase5': float(np.mean(f1s) - np.mean(base_f1)), 'diff_ci95_low': float(np.quantile(draws, .025)),
                         'diff_ci95_high': float(np.quantile(draws, .975))})
    s = pd.DataFrame(summ); s.to_csv(OUT / 'expB_uci_rocket_summary.csv', index=False); print(s.round(3).to_string())


if __name__ == '__main__':
    main()
