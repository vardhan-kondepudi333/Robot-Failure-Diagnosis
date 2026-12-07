"""Phase 11 Experiment A: how many labelled target-robot trials recover cross-robot performance (Handover).

Pre-specified protocol (fixed before any test scoring):
- Source robot: all its training trials. Target robot: k labelled training trials, k in K, sampled
  stratified by outcome with 10 random seeds. Unlabelled statistics of all target training trials may be used.
- Classifier settings are fixed to the frozen Phase 7 source model of each direction (no reselection).
- Methods: target_only, pooled (source + k target, global scaling), pooled_target_norm (each robot
  z-scored with its own unlabelled training statistics), coral (source features re-coloured to the target
  covariance, then pooled with the k target trials).
- Scored on the target robot's trials of the official test partition (same trials as the Phase 7
  within-robot and cross-robot results). Test data are used for scoring only. Validation scores are also reported.
Run:  python -m phase11.handover_adaptation
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from handover.model_pipeline import CLASSES, MODEL_FEATURES, make_classifier  # noqa: E402

FEAT = ROOT / 'data' / 'processed' / 'handover'
OUT = ROOT / 'reports' / 'phase11_artifacts'
BUNDLE = ROOT / 'models' / 'saved' / 'phase7' / 'handover_models.joblib'
SHORT = {'Toyota HSR': 'HSR', 'Kinova Gen3': 'Kinova'}
SEEDS = range(10)
PER_CLASS = (0, 1, 2, 4, 8)          # labelled target trials per outcome class -> k = 0, 4, 8, 16, 32
BOOT = 1000


def macro_f1(y, p) -> float:
    return float(f1_score(y, p, labels=CLASSES, average='macro', zero_division=0))


def zstats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = x.std(axis=0)
    return x.mean(axis=0), np.where(s > 0, s, 1.0)


def coral(source: np.ndarray, target: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """CORAL (Sun et al., 2016): whiten source covariance, re-colour with target covariance. Inputs are z-scored."""
    cs = np.cov(source, rowvar=False) + lam * np.eye(source.shape[1])
    ct = np.cov(target, rowvar=False) + lam * np.eye(source.shape[1])
    def mpow(c, p):
        w, v = np.linalg.eigh(c); w = np.clip(w, 1e-8, None)
        return (v * w ** p) @ v.T
    return source @ mpow(cs, -0.5) @ mpow(ct, 0.5)


def design(frame: pd.DataFrame) -> np.ndarray:
    return frame[list(MODEL_FEATURES)].to_numpy(dtype=float)


def task_col(frame: pd.DataFrame) -> np.ndarray:
    return (frame['task'].to_numpy() == 'human to robot handover').astype(float)[:, None]


def sample(frame: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    if per_class == 0:
        return frame.iloc[0:0]
    rng = np.random.default_rng(seed)
    parts = [g.iloc[rng.choice(len(g), min(per_class, len(g)), replace=False)] for _, g in frame.groupby('outcome')]
    return pd.concat(parts)


def fit_predict(method, cand, src, tgt_lab, tgt_unlab, evals):
    """Return predictions for each frame in evals (dict name -> frame)."""
    xs, xt, xu = design(src), design(tgt_lab), design(tgt_unlab)
    ys, yt = src.outcome.to_numpy(int), tgt_lab.outcome.to_numpy(int)
    if method == 'target_only':
        if len(tgt_lab) == 0:
            return None
        m, s = zstats(xt)
        train_x, train_y, tf = (xt - m) / s, yt, lambda x: (x - m) / s
        tasks = task_col(tgt_lab)
    elif method == 'pooled':
        allx = np.vstack([xs, xt]); m, s = zstats(allx)
        train_x, train_y, tf = (allx - m) / s, np.concatenate([ys, yt]), lambda x: (x - m) / s
        tasks = np.vstack([task_col(src), task_col(tgt_lab)])
    elif method in ('pooled_target_norm', 'coral'):
        ms, ss = zstats(xs); mt, st = zstats(xu)          # target stats: unlabelled target training trials
        zs, zt = (xs - ms) / ss, (xt - mt) / st
        if method == 'coral':
            zs = coral(zs, (xu - mt) / st)
        train_x, train_y, tf = np.vstack([zs, zt]), np.concatenate([ys, yt]), lambda x: (x - mt) / st
        tasks = np.vstack([task_col(src), task_col(tgt_lab)])
    else:
        raise ValueError(method)
    clf = make_classifier(cand).fit(np.hstack([train_x, tasks]), train_y)
    return {k: clf.predict(np.hstack([tf(design(f)), task_col(f)])).astype(int) for k, f in evals.items()}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tr, va, te = (pd.read_csv(FEAT / f'{p}_features.csv') for p in ('training', 'val', 'test'))
    bundle = joblib.load(BUNDLE)
    rows, preds = [], []
    methods = ('target_only', 'pooled', 'pooled_target_norm', 'coral')
    for source, model in bundle['source_models'].items():
        target = next(r for r in bundle['source_models'] if r != source)
        cand = model.candidate
        src, tgt = tr[tr.robot == source], tr[tr.robot == target]
        evals = {'test': te[te.robot == target], 'val': va[va.robot == target]}
        ks = list(PER_CLASS) + ['all']
        for method in methods:
            ck = OUT / 'expA_checkpoints' / f'{SHORT[source]}_{method}.pkl'
            if ck.exists():
                r0, p0 = pd.read_pickle(ck); rows += r0; preds += p0; print(source, method, 'resumed', flush=True); continue
            n_rows, n_preds = len(rows), len(preds)
            for pc in ks:
                for seed in (SEEDS if pc not in (0, 'all') else [0]):
                    lab = tgt if pc == 'all' else sample(tgt, pc, seed)
                    out = fit_predict(method, cand, src, lab, tgt, evals)
                    if out is None:
                        continue
                    for split, p in out.items():
                        y = evals[split].outcome.to_numpy(int)
                        rows.append({'direction': f'{SHORT[source]}_to_{SHORT[target]}', 'method': method, 'k_target': len(lab), 'per_class': pc,
                                     'seed': seed, 'split': split, 'macro_f1': macro_f1(y, p)})
                        if split == 'test':
                            preds.append(pd.DataFrame({'direction': f'{SHORT[source]}_to_{SHORT[target]}', 'method': method, 'per_class': str(pc), 'seed': seed,
                                                       'key': evals[split].key.to_numpy(), 'y_true': y, 'y_pred': p}))
            ck.parent.mkdir(parents=True, exist_ok=True); pd.to_pickle((rows[n_rows:], preds[n_preds:]), ck)
            print(source, method, 'done', flush=True)
    runs = pd.DataFrame(rows); runs.to_csv(OUT / 'expA_handover_adaptation_runs.csv', index=False)
    pr = pd.concat(preds); pr.to_csv(OUT / 'expA_handover_adaptation_test_predictions.csv', index=False)
    # summary with trial-bootstrap CI of the seed-averaged macro F1
    rng = np.random.default_rng(42); summ = []
    for (d, m, pc), g in pr.groupby(['direction', 'method', 'per_class']):
        piv_true = g[g.seed == g.seed.iloc[0]].set_index('key').y_true
        keys = piv_true.index.to_numpy(); y = piv_true.to_numpy()
        P = np.stack([s.set_index('key').loc[keys].y_pred.to_numpy() for _, s in g.groupby('seed')])
        obs = float(np.mean([macro_f1(y, p) for p in P]))
        draws = []
        for _ in range(BOOT):
            i = rng.integers(0, len(y), len(y)); draws.append(np.mean([macro_f1(y[i], p[i]) for p in P]))
        val = runs[(runs.direction == d) & (runs.method == m) & (runs.per_class.astype(str) == pc) & (runs.split == 'val')].macro_f1
        seedf1 = [macro_f1(y, p) for p in P]
        summ.append({'direction': d, 'method': m, 'per_class': pc, 'k_target': int(runs[(runs.direction == d) & (runs.method == m) & (runs.per_class.astype(str) == pc)].k_target.iloc[0]),
                     'n_seeds': len(P), 'test_macro_f1_mean': obs, 'seed_sd': float(np.std(seedf1)), 'ci95_low': float(np.quantile(draws, .025)),
                     'ci95_high': float(np.quantile(draws, .975)), 'val_macro_f1_mean': float(val.mean()), 'n_test': len(y)})
    s = pd.DataFrame(summ).sort_values(['direction', 'method', 'k_target']); s.to_csv(OUT / 'expA_handover_adaptation_summary.csv', index=False)
    ref = pd.read_csv(ROOT / 'reports' / 'phase7_artifacts' / 'test_metrics.csv').set_index('evaluation').macro_f1
    meta = {'reference_within_Kinova': float(ref['within_Kinova']), 'reference_within_HSR': float(ref['within_HSR']),
            'reference_cross_HSR_to_Kinova_no_adaptation': float(ref['cross_HSR_to_Kinova_no_adaptation']),
            'reference_cross_Kinova_to_HSR_no_adaptation': float(ref['cross_Kinova_to_HSR_no_adaptation']),
            'candidates': {SHORT[r]: m.candidate.name for r, m in bundle['source_models'].items()}, 'seeds': len(SEEDS), 'bootstrap': BOOT}
    (OUT / 'expA_meta.json').write_text(json.dumps(meta, indent=2))
    print(s.round(3).to_string())


if __name__ == '__main__':
    main()
