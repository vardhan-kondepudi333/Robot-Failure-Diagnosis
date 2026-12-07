"""Phase 11: reference distributions for an anomaly-score percentile (proposed replacement for the experimental severity index).

For every served detector, store quantiles (0-100) of anomaly scores on NORMAL held-out data:
- Phase 8A detectors: normal validation rows (the same rows that set the q95 threshold).
- UCI embedded detectors: out-of-fold normal scores from the Phase 5 nested evaluation (the rows that set the oof_normal_q95 threshold).
The percentile of a new score says what share of held-out normal recordings scored lower. It is a rank against
normal data, not a damage or health measure. The script also checks that each stored threshold sits at the
95th reference percentile, and measures on test data how the percentile separates normal from anomalous rows.
Run:  python -m phase11.anomaly_reference
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from additional_datasets.verification import anomaly_frames, load_saved  # noqa: E402

OUT = ROOT / 'reports' / 'phase11_artifacts'
REF = ROOT / 'models' / 'saved' / 'phase11' / 'anomaly_reference.json'
SERVED_8A = [('additional_dataset_01', 'abnormal_state'), ('additional_dataset_02', 'anomaly_detection'), ('additional_dataset_04', 'anomaly_detection'),
             ('additional_dataset_05', 'official_task_1'), ('additional_dataset_05', 'official_task_3'), ('additional_dataset_05', 'official_task_7')]


def percentile_of(score: np.ndarray, ref_q: np.ndarray) -> np.ndarray:
    return np.interp(score, ref_q, np.arange(101), left=0, right=100)


def main() -> None:
    REF.parent.mkdir(parents=True, exist_ok=True); refs, rows = {}, []
    tables = {d: load_saved(d) for d in ('additional_dataset_01', 'additional_dataset_02', 'additional_dataset_04', 'additional_dataset_05')}
    frames = anomaly_frames(tables)
    for d, t in SERVED_8A:
        f = frames[(d, t)]; b = joblib.load(ROOT / 'models' / 'saved' / 'phase8a' / f'{d}_{t}.joblib')
        score = lambda part: -b['detector'].score_samples(b['preprocessor'].transform(part[b['features']].to_numpy(dtype=np.float32)))
        val = f[(f.partition == 'val') & (~f.is_anomaly.astype(bool))]; test = f[f.partition == 'test']
        ref = score(val); q = np.quantile(ref, np.linspace(0, 1, 101))
        st = score(test); pct = percentile_of(st, q); ya = test.is_anomaly.astype(bool).to_numpy()
        refs[f'{d}:{t}'] = {'quantiles': q.tolist(), 'reference': 'normal validation rows', 'n_reference': int(len(ref)), 'threshold': float(b['threshold'])}
        rows.append({'detector': f'{d}:{t}', 'reference': 'normal validation', 'n_reference': len(ref), 'threshold_percentile': float(percentile_of(np.array([b['threshold']]), q)[0]),
                     'test_median_pct_normal': float(np.median(pct[~ya])), 'test_median_pct_anomalous': float(np.median(pct[ya])), 'test_auc_of_percentile': float(roc_auc_score(ya, pct)),
                     'test_auc_of_raw_score': float(roc_auc_score(ya, st))})
    oof = pd.read_csv(ROOT / 'reports' / 'phase5_artifacts' / 'anomaly_heldout_predictions.csv.gz')
    for lp in ('LP1', 'LP2', 'LP4', 'LP5'):
        b = joblib.load(ROOT / 'models' / 'saved' / 'phase5' / f'{lp.lower()}_final_bundle.joblib')['anomaly']
        o = oof[(oof.task == lp) & (oof.method == b['method']) & (oof.representation == b['representation'])].drop_duplicates(['repeat', 'fold', 'index'])
        ref = o[o.y_true == 0].score.to_numpy(); q = np.quantile(ref, np.linspace(0, 1, 101))
        refs[f'uci_robot_execution_failures:{lp}'] = {'quantiles': q.tolist(), 'reference': 'out-of-fold normal records (Phase 5 nested evaluation)', 'n_reference': int(len(ref)), 'threshold': float(b['threshold'])}
        pct = percentile_of(o.score.to_numpy(), q); ya = o.y_true.to_numpy() == 1
        rows.append({'detector': f'uci_robot_execution_failures:{lp}', 'reference': 'out-of-fold normal', 'n_reference': len(ref), 'threshold_percentile': float(percentile_of(np.array([b['threshold']]), q)[0]),
                     'test_median_pct_normal': float(np.median(pct[~ya])), 'test_median_pct_anomalous': float(np.median(pct[ya])), 'test_auc_of_percentile': float(roc_auc_score(ya, pct)),
                     'test_auc_of_raw_score': float(roc_auc_score(ya, o.score.to_numpy()))})
    REF.write_text(json.dumps({'note': 'Phase 11 anomaly-score percentile references (normal held-out data). Percentile = share of normal reference scores below the score.', 'detectors': refs}, indent=1))
    res = pd.DataFrame(rows); res.to_csv(OUT / 'expD_anomaly_percentile.csv', index=False); print(res.round(3).to_string())


if __name__ == '__main__':
    main()
