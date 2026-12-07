"""Phase 12 (research-level analysis): one pre-declared family of hypothesis tests over the Phase 11 experiments,
with paired bootstrap p-values and Holm-Bonferroni correction for multiple comparisons.

Each test compares two systems on the SAME evaluation units (trials, records, rows or cycles) and resamples those
units (or independent groups) with replacement, 5000 times. Two-sided bootstrap p-value:
    p = min(1, 2 * min(P(d* <= 0), P(d* >= 0)))
(with the +1 correction of Davison and Hinkley to avoid p = 0). Holm-Bonferroni is applied across the whole family.
Families of tests and the direction of each estimate were fixed before this script was run; nothing is dropped.
Run:  python -m phase11.hypothesis_tests
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest  # noqa: F401  (documents the detector family)
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phase11.calibration import ece, fit_temperature, temper  # noqa: E402

A = ROOT / 'reports' / 'phase11_artifacts'
OUT = ROOT / 'reports' / 'phase12_artifacts'
B, SEED, ALPHA = 5000, 20261202, 0.05
rng = np.random.default_rng(SEED)


def mf1(y, p, labels):
    """Macro F1 over a fixed label list (same definition as sklearn with zero_division=0), vectorised for speed."""
    k = len(labels); lut = {l: i for i, l in enumerate(labels)}
    yi = np.fromiter((lut.get(v, -1) for v in y), int, len(y)); pi = np.fromiter((lut.get(v, -1) for v in p), int, len(p))
    m = (yi >= 0) & (pi >= 0)
    cm = np.bincount(yi[m] * k + pi[m], minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float); fp = (pi[:, None] == np.arange(k)).sum(0) - tp; fn = (yi[:, None] == np.arange(k)).sum(0) - tp
    den = 2 * tp + fp + fn
    return float(np.mean(np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)))


def p_two_sided(draws: np.ndarray) -> float:
    n = len(draws)
    lo = (np.sum(draws <= 0) + 1) / (n + 1); hi = (np.sum(draws >= 0) + 1) / (n + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def row(test_id, rq, hypothesis, a_name, b_name, est, draws, unit, n):
    return {'test_id': test_id, 'rq': rq, 'hypothesis': hypothesis, 'system_a': a_name, 'system_b': b_name, 'estimate_a_minus_b': float(est),
            'ci95_low': float(np.quantile(draws, .025)), 'ci95_high': float(np.quantile(draws, .975)), 'p_bootstrap': p_two_sided(draws),
            'resampled_unit': unit, 'n_units': int(n)}


def family_a(rows):
    """RQ2: labelled target-robot trials vs zero-label transfer, and vs the within-robot model."""
    p = pd.read_csv(A / 'expA_handover_adaptation_test_predictions.csv'); p['per_class'] = p.per_class.astype(str)
    w = pd.read_csv(ROOT / 'reports' / 'phase7_artifacts' / 'test_predictions.csv')
    labels = [0, 1, 2, 3]
    specs = [('A1', 'HSR_to_Kinova', 'pooled', '8', 'pooled', '0', 'HSR→Kinova: 32 labelled Kinova trials (pooled) vs zero-label pooled transfer'),
             ('A2', 'Kinova_to_HSR', 'pooled_target_norm', '2', 'pooled_target_norm', '0', 'Kinova→HSR: 8 labelled HSR trials (per-robot scaling) vs zero-label'),
             ('A3', 'HSR_to_Kinova', 'coral', '0', 'pooled', '0', 'HSR→Kinova, zero labels: CORAL vs no alignment'),
             ('A4', 'HSR_to_Kinova', 'pooled', 'all', 'within', None, 'HSR→Kinova: all Kinova trials + HSR data vs Phase 7 within-Kinova model'),
             ('A5', 'HSR_to_Kinova', 'pooled', '8', 'within', None, 'HSR→Kinova: 32 labelled Kinova trials (pooled) vs Phase 7 within-Kinova model')]
    for tid, d, ma, ka, mb, kb, hyp in specs:
        ga = p[(p.direction == d) & (p.method == ma) & (p.per_class == ka)]
        keys = ga[ga.seed == ga.seed.iloc[0]].key.to_numpy()
        y = ga[ga.seed == ga.seed.iloc[0]].set_index('key').y_true.loc[keys].to_numpy()
        PA = np.stack([s.set_index('key').y_pred.loc[keys].to_numpy() for _, s in ga.groupby('seed')])
        if mb == 'within':
            wb = w[w.experiment == 'within_Kinova'].set_index('key')
            PB = wb.y_pred.loc[keys].to_numpy()[None, :]; bname = 'Phase 7 within-Kinova (61 trials)'
        else:
            gb = p[(p.direction == d) & (p.method == mb) & (p.per_class == kb)]
            PB = np.stack([s.set_index('key').y_pred.loc[keys].to_numpy() for _, s in gb.groupby('seed')]); bname = f'{mb} k={kb}'
        f = lambda i: np.mean([mf1(y[i], q[i], labels) for q in PA]) - np.mean([mf1(y[i], q[i], labels) for q in PB])
        allidx = np.arange(len(y)); est = f(allidx)
        draws = np.array([f(rng.integers(0, len(y), len(y))) for _ in range(B)])  
        rows.append(row(tid, 'RQ2 cross-robot adaptation', hyp, f'{ma} k={ka}', bname, est, draws, 'test trial', len(y)))


def family_b(rows):
    """RQ3: raw time-series models vs Phase 5 feature-based nested CV (paired over independent record groups)."""
    pr = pd.read_csv(A / 'expB_uci_rocket_predictions.csv.gz')
    for task in ('LP1', 'LP2', 'LP3', 'LP4', 'LP5'):
        base = pd.read_csv(ROOT / 'reports' / 'phase5_artifacts' / 'nested_overlap' / f'{task}_predictions.csv.gz'); base = base[base.family_algorithm == 'AUTO']
        labels = sorted(base.y_true.unique()); b0 = base[base.repeat == 0].set_index('record_id')
        recs = b0.index.to_numpy(); y = b0.y_true.loc[recs].to_numpy(); grp = b0.group.loc[recs].to_numpy()
        PB = np.stack([g.set_index('record_id').y_pred.loc[recs].to_numpy() for _, g in base.groupby('repeat')])
        ug = np.unique(grp); idx = {k: np.where(grp == k)[0] for k in ug}
        for model in ('MiniRocket', 'MultiRocket'):
            g = pr[(pr.task == task) & (pr.model == model)]
            PA = np.stack([s.set_index('record_id').y_pred.loc[recs].to_numpy() for _, s in g.groupby('repeat')])
            f = lambda i: np.mean([mf1(y[i], q[i], labels) for q in PA]) - np.mean([mf1(y[i], q[i], labels) for q in PB])
            est = f(np.arange(len(y)))
            draws = np.array([f(np.concatenate([idx[k] for k in rng.choice(ug, len(ug))])) for _ in range(B)])
            rows.append(row(f'B-{task}-{model}', 'RQ3 raw-signal models', f'UCI {task}: {model} vs Phase 5 feature-based nested CV', model, 'Phase 5 features', est, draws, 'record group', len(ug)))


def family_c(rows):
    """RQ4: temperature scaling lowers test ECE (paired over test rows)."""
    from additional_datasets.verification import classification_frames, load_saved
    hb = joblib.load(ROOT / 'models' / 'saved' / 'phase7' / 'handover_models.joblib')['main']
    va, te = (pd.read_csv(ROOT / 'data' / 'processed' / 'handover' / f'{s}_features.csv') for s in ('val', 'test'))
    ix = {c: i for i, c in enumerate(hb.classes_)}
    sets = {'handover:outcome': (hb.predict_proba(va), va.outcome.map(ix).to_numpy(), hb.predict_proba(te), te.outcome.map(ix).to_numpy())}
    tables = {d: load_saved(d) for d in ('additional_dataset_01', 'additional_dataset_02', 'additional_dataset_03', 'additional_dataset_04')}
    frames = classification_frames(tables)
    for d, t in [('additional_dataset_01', 'grip_lost'), ('additional_dataset_01', 'protective_stop'), ('additional_dataset_02', 'failure_diagnosis_unseen_settings'),
                 ('additional_dataset_03', 'contact_classification'), ('additional_dataset_04', 'screw_failure_diagnosis')]:
        fr, lab = frames[(d, t)]; b = joblib.load(ROOT / 'models' / 'saved' / 'phase8a' / f'{d}_{t}.joblib'); ci = {c: i for i, c in enumerate(b['pipeline'].classes_)}
        v, s = fr[fr.partition == 'val'], fr[fr.partition == 'test']
        X = lambda z: z[b['features']].to_numpy(dtype=np.float32)
        sets[f'{d}:{t}'] = (b['pipeline'].predict_proba(X(v)), v[lab].map(ci).to_numpy(), b['pipeline'].predict_proba(X(s)), s[lab].map(ci).to_numpy())
    for name, (pv, yv, pt, yt) in sets.items():
        T = fit_temperature(pv, yv); pc = temper(pt, T)
        f = lambda i: ece(pc[i], yt[i]) - ece(pt[i], yt[i])
        est = f(np.arange(len(yt)))
        draws = np.array([f(rng.integers(0, len(yt), len(yt))) for _ in range(B)])
        rows.append(row(f'C-{name.split(":")[-1]}', 'RQ4 calibration', f'{name}: ECE after temperature scaling vs raw (negative = better)', 'calibrated', 'raw', est, draws, 'test row', len(yt)))


def family_f(rows):
    """RQ5: labelled samples from new voraus-AD settings vs the frozen model, on identical evaluation samples."""
    p = pd.read_csv(A / 'expF_voraus_fewshot_predictions.csv.gz'); frozen = p[p.k_per_class == 0].set_index('sample').y_pred
    labels = sorted(p.y_true.unique())
    for k in (1, 5):
        g = p[p.k_per_class == k]
        diffs = []
        units = None
        for _, s in g.groupby('seed'):
            s = s.set_index('sample'); units = s.index.to_numpy()
            diffs.append((s.y_true.to_numpy(), s.y_pred.to_numpy(), frozen.loc[s.index].to_numpy()))
        est = np.mean([mf1(y, a, labels) - mf1(y, b, labels) for y, a, b in diffs])
        draws = []
        for _ in range(B):
            vals = []
            for y, a, b in diffs:
                i = rng.integers(0, len(y), len(y)); vals.append(mf1(y[i], a[i], labels) - mf1(y[i], b[i], labels))
            draws.append(np.mean(vals))
        rows.append(row(f'F-k{k}', 'RQ5 commissioning data', f'voraus-AD: {k} labelled sample(s) per class from the new settings vs frozen model', f'refit k={k}', 'frozen', est, np.asarray(draws), 'test sample', len(units)))


def family_g(rows):
    """RQ5: frozen ME-AD detector re-standardised with 10 healthy new-operation cycles vs unchanged, paired over cycles."""
    from additional_datasets.verification import load_saved
    t = load_saved('additional_dataset_05')
    for task in (2, 4, 5, 6):
        f = t[t.task == f'official_task_{task}']; b = joblib.load(ROOT / 'models' / 'saved' / 'phase8a' / f'additional_dataset_05_official_task_{task}.joblib')
        X = lambda d: d[b['features']].to_numpy(dtype=np.float32)
        test = f[f.partition == 'test']; healthy = test[~test.is_anomaly.astype(bool)].sort_values('cycle_position'); faulty = test[test.is_anomaly.astype(bool)]
        adapt, ev = healthy.iloc[:10], pd.concat([healthy.iloc[10:], faulty]); y = ev.is_anomaly.astype(bool).to_numpy()
        imp = b['preprocessor'].steps[0][1]; za = imp.transform(X(adapt)); mu, sd = za.mean(0), za.std(0); sd = np.where(sd > 1e-9, sd, 1.0)
        sa = -b['detector'].score_samples((imp.transform(X(ev)) - mu) / sd); sb = -b['detector'].score_samples(b['preprocessor'].transform(X(ev)))
        est = roc_auc_score(y, sa) - roc_auc_score(y, sb)
        pos, neg = np.where(y)[0], np.where(~y)[0]; draws = []
        for _ in range(B):
            i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
            draws.append(roc_auc_score(y[i], sa[i]) - roc_auc_score(y[i], sb[i]))
        rows.append(row(f'G-task{task}', 'RQ5 commissioning data', f'ME-AD task {task}: frozen detector re-standardised with 10 healthy new-operation cycles vs unchanged (ROC-AUC)',
                        'renormalise k=10', 'frozen', est, np.asarray(draws), 'test cycle (stratified)', len(y)))


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p); m = len(p); adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i])); adj[i] = running
    return adj


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True); rows = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for fam in (family_a, family_b, family_c, family_f, family_g):
            fam(rows); print(fam.__name__, 'done', flush=True)
    res = pd.DataFrame(rows); res['p_holm'] = holm(res.p_bootstrap.to_numpy()); res['significant_holm_0.05'] = res.p_holm < ALPHA
    res.to_csv(OUT / 'hypothesis_tests.csv', index=False)
    print(res[['test_id', 'estimate_a_minus_b', 'ci95_low', 'ci95_high', 'p_bootstrap', 'p_holm', 'significant_holm_0.05']].round(4).to_string())


if __name__ == '__main__':
    main()
