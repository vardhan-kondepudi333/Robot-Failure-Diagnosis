"""Phase 11 Experiment C: post-hoc calibration and split-conformal prediction sets for the frozen classifiers.

The frozen models are loaded and never refitted. For each served classifier that has separate validation and
test partitions (Handover and the five Phase 8A classifiers):
  1. Temperature scaling: one parameter T fitted on validation log-probabilities by minimising NLL.
  2. Split-conformal (LAC score 1 - p_true) at alpha = 0.10 on calibrated validation probabilities, both marginal and
     class-conditional (Mondrian, one threshold per class; this is the variant shown in the dashboard).
  3. Test: ECE (15 equal-width bins, top label), Brier score, NLL, accuracy of the unchanged top-1 prediction,
     empirical coverage, mean set size, singleton rate.
Caveat: validation data were also used for model selection in Phases 7/8A, so calibration on them is mildly optimistic.
UCI models are trained on all records (no held-out partition) and are not covered.
Run:  python -m phase11.calibration
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from additional_datasets.verification import classification_frames, load_saved  # noqa: E402

OUT = ROOT / 'reports' / 'phase11_artifacts'
CAL_DIR = ROOT / 'models' / 'saved' / 'phase11'
ALPHA, BINS, EPS = 0.10, 15, 1e-12
SERVED = [('additional_dataset_01', 'grip_lost'), ('additional_dataset_01', 'protective_stop'), ('additional_dataset_02', 'failure_diagnosis_unseen_settings'),
          ('additional_dataset_03', 'contact_classification'), ('additional_dataset_04', 'screw_failure_diagnosis')]


def ece(p: np.ndarray, y: np.ndarray) -> float:
    conf, pred = p.max(1), p.argmax(1); edges = np.linspace(0, 1, BINS + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def reliability(p: np.ndarray, y: np.ndarray) -> list[dict]:
    conf, pred = p.max(1), p.argmax(1); edges = np.linspace(0, 1, BINS + 1); out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out.append({'bin_low': lo, 'bin_high': hi, 'count': int(m.sum()), 'mean_confidence': float(conf[m].mean()), 'accuracy': float((pred[m] == y[m]).mean())})
    return out


def brier(p, y) -> float:
    oh = np.eye(p.shape[1])[y]; return float(((p - oh) ** 2).sum(1).mean())


def nll(p, y) -> float:
    return float(-np.log(np.clip(p[np.arange(len(y)), y], EPS, 1)).mean())


def temper(p: np.ndarray, t: float) -> np.ndarray:
    z = np.log(np.clip(p, EPS, 1)) / t; z -= z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def fit_temperature(p, y) -> float:
    res = minimize_scalar(lambda lt: nll(temper(p, float(np.exp(lt))), y), bounds=(-3, 3), method='bounded')
    return float(np.exp(res.x))


def conformal_q(p, y, alpha=ALPHA) -> float:
    s = 1 - p[np.arange(len(y)), y]; n = len(s); level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(s, level, method='higher'))


def sets(p, q) -> np.ndarray:
    return (1 - p) <= q


def mondrian_q(p, y, k, alpha=ALPHA) -> list[float]:
    """Class-conditional (Mondrian) conformal thresholds: one quantile per true class, so coverage holds within every class."""
    out = []
    for c in range(k):
        s = 1 - p[y == c, c]
        if len(s) == 0:
            out.append(1.0); continue
        n = len(s); level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
        out.append(float(np.quantile(s, level, method='higher')))
    return out


def evaluate(name: str, pv, yv, pt, yt, classes) -> tuple[dict, dict, list]:
    t = fit_temperature(pv, yv); pv_c, pt_c = temper(pv, t), temper(pt, t)
    q = conformal_q(pv_c, yv); S = sets(pt_c, q)
    cov = S[np.arange(len(yt)), yt]
    per_class = {str(classes[c]): float(cov[yt == c].mean()) for c in range(len(classes)) if (yt == c).any()}
    qm = mondrian_q(pv_c, yv, len(classes)); Sm = (1 - pt_c) <= np.asarray(qm)[None, :]
    covm = Sm[np.arange(len(yt)), yt]
    per_class_m = {str(classes[c]): float(covm[yt == c].mean()) for c in range(len(classes)) if (yt == c).any()}
    row = {'model': name, 'classes': len(classes), 'n_val': len(yv), 'n_test': len(yt), 'temperature': t,
           'test_accuracy_top1': float((pt.argmax(1) == yt).mean()), 'top1_unchanged_by_calibration': bool((pt.argmax(1) == pt_c.argmax(1)).all()),
           'ece_raw': ece(pt, yt), 'ece_calibrated': ece(pt_c, yt), 'brier_raw': brier(pt, yt), 'brier_calibrated': brier(pt_c, yt),
           'nll_raw': nll(pt, yt), 'nll_calibrated': nll(pt_c, yt), 'conformal_alpha': ALPHA, 'conformal_qhat': q,
           'coverage_target': 1 - ALPHA, 'test_coverage': float(cov.mean()), 'min_class_coverage': float(min(per_class.values())),
           'mean_set_size': float(S.sum(1).mean()), 'singleton_rate': float((S.sum(1) == 1).mean()), 'empty_set_rate': float((S.sum(1) == 0).mean()),
           'mondrian_test_coverage': float(covm.mean()), 'mondrian_min_class_coverage': float(min(per_class_m.values())),
           'mondrian_mean_set_size': float(Sm.sum(1).mean()), 'mondrian_singleton_rate': float((Sm.sum(1) == 1).mean())}
    cal = {'temperature': t, 'conformal_alpha': ALPHA, 'conformal_qhat': q, 'mondrian_qhat': qm, 'classes': [str(c) for c in classes]}
    rel = [{'model': name, 'kind': k, **b} for k, pp in (('raw', pt), ('calibrated', pt_c)) for b in reliability(pp, yt)]
    return row, {**cal, 'per_class_coverage': per_class, 'mondrian_per_class_coverage': per_class_m}, rel


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True); CAL_DIR.mkdir(parents=True, exist_ok=True)
    rows, cals, rels = [], {}, []
    # Handover (frozen Phase 7 main model)
    hb = joblib.load(ROOT / 'models' / 'saved' / 'phase7' / 'handover_models.joblib')['main']
    va, te = (pd.read_csv(ROOT / 'data' / 'processed' / 'handover' / f'{p}_features.csv') for p in ('val', 'test'))
    idx = {c: i for i, c in enumerate(hb.classes_)}
    r, c, rel = evaluate('handover_failure_detection:outcome_classification', hb.predict_proba(va), va.outcome.map(idx).to_numpy(), hb.predict_proba(te), te.outcome.map(idx).to_numpy(),
                         ['success', 'no approach', 'no grasp or release', 'drop'])
    rows.append(r); cals['handover_failure_detection:outcome_classification'] = c; rels += rel; print(r['model'], 'done', flush=True)
    tables = {d: load_saved(d) for d in ('additional_dataset_01', 'additional_dataset_02', 'additional_dataset_03', 'additional_dataset_04')}
    frames = classification_frames(tables)
    for d, t in SERVED:
        frame, label = frames[(d, t)]
        b = joblib.load(ROOT / 'models' / 'saved' / 'phase8a' / f'{d}_{t}.joblib'); classes = list(b['pipeline'].classes_)
        ci = {c: i for i, c in enumerate(classes)}
        v, s = frame[frame.partition == 'val'], frame[frame.partition == 'test']
        pv = b['pipeline'].predict_proba(v[b['features']].to_numpy(dtype=np.float32)); pt = b['pipeline'].predict_proba(s[b['features']].to_numpy(dtype=np.float32))
        r, c, rel = evaluate(f'{d}:{t}', pv, v[label].map(ci).to_numpy(), pt, s[label].map(ci).to_numpy(), classes)
        rows.append(r); cals[f'{d}:{t}'] = c; rels += rel; print(r['model'], 'done', flush=True)
    res = pd.DataFrame(rows); res.to_csv(OUT / 'expC_calibration_conformal.csv', index=False)
    pd.DataFrame(rels).to_csv(OUT / 'expC_reliability_bins.csv', index=False)
    (CAL_DIR / 'calibration.json').write_text(json.dumps({'note': 'Phase 11 post-hoc calibrators. Frozen models are unchanged; apply temperature to log-probabilities, '
                                                                   'then include class c when 1 - p_c <= mondrian_qhat[c] (class-conditional, served) or <= conformal_qhat (marginal, reported only).', 'models': cals}, indent=2))
    print(res.round(3).to_string())


if __name__ == '__main__':
    main()
