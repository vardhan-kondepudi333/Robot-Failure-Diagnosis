"""Phase 13 Experiment J: robustness of the FROZEN served Phase 8A classifiers to two simulated input faults.

  1. Additive Gaussian noise on every input feature, sigma = level x (training-partition std of that feature),
     levels 0.1, 0.25, 0.5, 1.0; 10 noise seeds per level.
  2. Loss of one whole sensor signal: every feature derived from that signal is set to missing, which the served
     pipeline's own SimpleImputer replaces with the TRAINING median (the behaviour a deployed pipeline would show
     if that channel stopped reporting). One signal at a time.
Only the TEST partition is corrupted; models are loaded and used for prediction only (never refitted).
This is a simulated stress test, not a measurement of real sensor faults. Run:  python -m phase13.robustness
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from additional_datasets.verification import classification_frames, load_saved  # noqa: E402
from phase11.hypothesis_tests import mf1  # noqa: E402
from phase13.ensembles import TASKS  # noqa: E402

OUT = ROOT / 'reports' / 'phase13_artifacts'
LEVELS, SEEDS = (0.1, 0.25, 0.5, 1.0), 10
SUFFIX = re.compile(r'_(roll_mean|roll_std|mean|std|min|max|rms|range|diff_std|diff_peak)$')


def signal_of(feature: str) -> str:
    return SUFFIX.sub('', feature)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {d: load_saved(d) for d in ('additional_dataset_01', 'additional_dataset_02', 'additional_dataset_03', 'additional_dataset_04')}
    frames = classification_frames(tables)
    noise_rows, loss_rows = [], []
    for d, t in TASKS:
        frame, label = frames[(d, t)]
        b = joblib.load(ROOT / 'models' / 'saved' / 'phase8a' / f'{d}_{t}.joblib'); pipe, feats = b['pipeline'], b['features']
        labels = list(pipe.classes_)
        tr, te = frame[frame.partition == 'train'], frame[frame.partition == 'test']
        Xte = te[feats].to_numpy(dtype=np.float64); yte = te[label].to_numpy()
        sd = np.nanstd(tr[feats].to_numpy(dtype=np.float64), axis=0)
        clean = mf1(yte, pipe.predict(Xte.astype(np.float32)), labels)
        noise_rows.append({'dataset_id': d, 'task': t, 'level': 0.0, 'macro_f1_mean': clean, 'macro_f1_sd': 0.0, 'clean_macro_f1': clean})
        for lv in LEVELS:
            f = []
            for s in range(SEEDS):
                rng = np.random.default_rng(1000 * s + int(lv * 100))
                f.append(mf1(yte, pipe.predict((Xte + rng.normal(0, 1, Xte.shape) * sd * lv).astype(np.float32)), labels))
            noise_rows.append({'dataset_id': d, 'task': t, 'level': lv, 'macro_f1_mean': float(np.mean(f)), 'macro_f1_sd': float(np.std(f)), 'clean_macro_f1': clean})
        sig = pd.Series([signal_of(c) for c in feats])
        for s_name in sig.unique():
            X = Xte.copy(); X[:, (sig == s_name).to_numpy()] = np.nan
            f = mf1(yte, pipe.predict(X.astype(np.float32)), labels)
            loss_rows.append({'dataset_id': d, 'task': t, 'signal': s_name, 'features_removed': int((sig == s_name).sum()),
                              'macro_f1': f, 'clean_macro_f1': clean, 'drop': clean - f})
        print(d, t, 'clean', round(clean, 3), flush=True)
    nz = pd.DataFrame(noise_rows); nz['relative_retained'] = nz.macro_f1_mean / nz.clean_macro_f1
    nz.to_csv(OUT / 'expJ_noise_robustness.csv', index=False)
    ls = pd.DataFrame(loss_rows); ls.to_csv(OUT / 'expJ_sensor_loss.csv', index=False)
    summ = ls.sort_values('drop', ascending=False).groupby(['dataset_id', 'task']).agg(
        signals=('signal', 'size'), clean_macro_f1=('clean_macro_f1', 'first'), worst_signal=('signal', 'first'), worst_drop=('drop', 'first'),
        median_drop=('drop', 'median'), signals_with_drop_over_0_05=('drop', lambda x: int((x > 0.05).sum()))).reset_index()
    summ.to_csv(OUT / 'expJ_sensor_loss_summary.csv', index=False)
    print(nz.pivot_table(index='task', columns='level', values='macro_f1_mean').round(3).to_string()); print(summ.round(3).to_string())


if __name__ == '__main__':
    main()
