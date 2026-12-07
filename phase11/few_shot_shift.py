"""Phase 11 Experiments F and G: does a little data from the NEW condition fix the two shift failures?

F (voraus-AD, unseen recording settings): add k labelled samples per class from the held-out test settings to the
  training data, refit the frozen configuration (same pipeline and hyper-parameters, via sklearn.clone), and score the
  remaining test samples. k = 0, 1, 2, 3, 5 per class, 10 random seeds each. k = 0 reproduces the frozen model.
G (ME-AD, unseen operations, official tasks 2, 4, 5, 6): the detector needs only NORMAL data, so the adaptation data
  are the first k healthy cycles of the new operation (cycle positions 30, 31, ...; chronological, as they would arrive).
  Those cycles are removed from the evaluation. Methods:
    frozen            - the saved detector, unchanged (scored on the same reduced test set)
    renormalise       - frozen Isolation Forest, but features standardised with the k new-operation cycles
    refit_pooled      - new Isolation Forest (same settings) on training-operation normal cycles + k new cycles
    refit_new_only    - new Isolation Forest on the k new-operation cycles only (k >= 5)
  k = 2, 5, 10. Metric: ROC-AUC on the remaining healthy (40 - k) and all 50 faulty cycles; seen-operation tasks
  1, 3, 7 are shown as references with the frozen detector.
The frozen model files are never written. Run:  python -m phase11.few_shot_shift
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from additional_datasets.verification import classification_frames, load_saved  # noqa: E402

OUT = ROOT / 'reports' / 'phase11_artifacts'
M = ROOT / 'models' / 'saved' / 'phase8a'
SEEDS, BOOT = range(10), 1000


def voraus() -> pd.DataFrame:
    frame, label = classification_frames({'additional_dataset_02': load_saved('additional_dataset_02'), 'additional_dataset_01': load_saved('additional_dataset_01'),
                                          'additional_dataset_03': load_saved('additional_dataset_03'), 'additional_dataset_04': load_saved('additional_dataset_04')})[('additional_dataset_02', 'failure_diagnosis_unseen_settings')]
    b = joblib.load(M / 'additional_dataset_02_failure_diagnosis_unseen_settings.joblib')
    feats, classes = b['features'], list(b['pipeline'].classes_)
    train, test = frame[frame.partition == 'train'], frame[frame.partition == 'test']
    rows, preds = [], []
    for k in (0, 1, 2, 3, 5):
        for seed in (SEEDS if k else [0]):
            rng = np.random.default_rng(seed)
            take = [] if k == 0 else [i for _, g in test.groupby(label) for i in rng.choice(g.index.to_numpy(), min(k, len(g) - 1), replace=False)]
            adapt, evalset = test.loc[take], test.drop(index=take)
            fit = pd.concat([train, adapt])
            model = b['pipeline'] if k == 0 else clone(b['pipeline']).fit(fit[feats].to_numpy(dtype=np.float32), fit[label].to_numpy())
            p = model.predict(evalset[feats].to_numpy(dtype=np.float32))
            rows.append({'k_per_class': k, 'seed': seed, 'n_adapt': len(adapt), 'n_eval': len(evalset), 'macro_f1': f1_score(evalset[label], p, labels=classes, average='macro', zero_division=0),
                         'accuracy': float((p == evalset[label].to_numpy()).mean())})
            preds.append(pd.DataFrame({'k_per_class': k, 'seed': seed, 'sample': evalset.index, 'setting': evalset.setting.to_numpy(), 'y_true': evalset[label].to_numpy(), 'y_pred': p}))
        print('voraus k', k, 'done', flush=True)
    runs = pd.DataFrame(rows)
    summ = runs.groupby('k_per_class').agg(seeds=('seed', 'size'), n_eval=('n_eval', 'mean'), macro_f1_mean=('macro_f1', 'mean'), macro_f1_sd=('macro_f1', 'std'),
                                           macro_f1_min=('macro_f1', 'min'), macro_f1_max=('macro_f1', 'max'), accuracy_mean=('accuracy', 'mean')).reset_index()
    runs.to_csv(OUT / 'expF_voraus_fewshot_runs.csv', index=False); summ.to_csv(OUT / 'expF_voraus_fewshot_summary.csv', index=False)
    pd.concat(preds).to_csv(OUT / 'expF_voraus_fewshot_predictions.csv.gz', index=False)
    return summ


def auc_ci(y, s, rng) -> tuple[float, float]:
    d = []
    pos, neg = np.where(y)[0], np.where(~y)[0]
    for _ in range(BOOT):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        d.append(roc_auc_score(y[i], s[i]))
    return float(np.quantile(d, .025)), float(np.quantile(d, .975))


def me_ad() -> pd.DataFrame:
    t = load_saved('additional_dataset_05'); rng = np.random.default_rng(42); rows = []
    for task in range(1, 8):
        f = t[t.task == f'official_task_{task}']
        b = joblib.load(M / f'additional_dataset_05_official_task_{task}.joblib'); feats = b['features']
        normal_train = f[(f.partition.isin(['train', 'val'])) & (~f.is_anomaly.astype(bool))]
        test = f[f.partition == 'test']
        healthy = test[~test.is_anomaly.astype(bool)].sort_values('cycle_position'); faulty = test[test.is_anomaly.astype(bool)]
        X = lambda d: d[feats].to_numpy(dtype=np.float32)
        seen = task in (1, 3, 7)
        for k in ((0,) if seen else (0, 2, 5, 10)):
            adapt = healthy.iloc[:k]; ev = pd.concat([healthy.iloc[k:], faulty]); y = ev.is_anomaly.astype(bool).to_numpy()
            scores = {'frozen': -b['detector'].score_samples(b['preprocessor'].transform(X(ev)))}
            if k:
                imp = b['preprocessor'].steps[0][1]
                za = imp.transform(X(adapt)); mu, sd = za.mean(0), za.std(0); sd = np.where(sd > 1e-9, sd, 1.0)
                scores['renormalise'] = -b['detector'].score_samples((imp.transform(X(ev)) - mu) / sd)
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    pooled = clone(b['preprocessor']).fit(np.vstack([X(normal_train), X(adapt)]))
                    det = IsolationForest(n_estimators=300, random_state=42, n_jobs=-1).fit(pooled.transform(np.vstack([X(normal_train), X(adapt)])))
                    scores['refit_pooled'] = -det.score_samples(pooled.transform(X(ev)))
                    if k >= 5:
                        own = clone(b['preprocessor']).fit(X(adapt))
                        det2 = IsolationForest(n_estimators=300, random_state=42, n_jobs=-1).fit(own.transform(X(adapt)))
                        scores['refit_new_only'] = -det2.score_samples(own.transform(X(ev)))
            for method, s in scores.items():
                lo, hi = auc_ci(y, s, rng)
                rows.append({'task': f'official_task_{task}', 'operations': 'seen' if seen else 'unseen', 'k_new_normal_cycles': k, 'method': method,
                             'n_healthy_eval': int((~y).sum()), 'n_faulty_eval': int(y.sum()), 'roc_auc': float(roc_auc_score(y, s)), 'ci95_low': lo, 'ci95_high': hi})
        print('ME-AD task', task, 'done', flush=True)
    res = pd.DataFrame(rows); res.to_csv(OUT / 'expG_me_ad_fewshot.csv', index=False)
    return res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print(voraus().round(3).to_string())
    print(me_ad().round(3).to_string())


if __name__ == '__main__':
    main()
