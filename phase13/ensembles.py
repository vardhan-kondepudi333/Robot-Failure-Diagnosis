"""Phase 13 Experiment I: does a soft-voting ensemble of the top validation candidates beat the single served model?

For each Phase 8A classification task, the three best candidates on the Phase 8A VALIDATION leaderboard that expose
predict_proba (distinct algorithms; SVM_RBF is skipped because the Phase 8A SVM has no probability output) are refitted on
the TRAIN partition with exactly the Phase 8A make_model() settings, and their class probabilities are averaged.
Selection uses validation only; the test partition is scored once. The served Phase 8A models are loaded and only
used for prediction; they are never refitted or overwritten. Ensembles are research artefacts, not served.
Run:  python -m phase13.ensembles
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from additional_datasets.evaluation import _limit, make_model  # noqa: E402
from additional_datasets.verification import classification_frames, load_saved  # noqa: E402
from phase11.hypothesis_tests import mf1  # noqa: E402

OUT = ROOT / 'reports' / 'phase13_artifacts'
LB = ROOT / 'reports' / 'phase8a_artifacts'
TASKS = [('additional_dataset_01', 'grip_lost'), ('additional_dataset_01', 'protective_stop'),
         ('additional_dataset_02', 'failure_diagnosis_known_settings'), ('additional_dataset_02', 'failure_diagnosis_unseen_settings'),
         ('additional_dataset_03', 'contact_classification'), ('additional_dataset_04', 'screw_failure_diagnosis')]
TOP = 3


def top_candidates(d, t):
    lb = pd.read_csv(LB / f'leaderboard_{d}_{t}.csv').sort_values('val_macro_f1', ascending=False)
    lb = lb[lb.algorithm != 'SVM_RBF'].drop_duplicates('algorithm')
    return [(r.algorithm, json.loads(r.params), float(r.val_macro_f1)) for r in lb.head(TOP).itertuples()]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {d: load_saved(d) for d in ('additional_dataset_01', 'additional_dataset_02', 'additional_dataset_03', 'additional_dataset_04')}
    frames = classification_frames(tables)
    rows, preds = [], []
    for d, t in TASKS:
        frame, label = frames[(d, t)]
        served = joblib.load(ROOT / 'models' / 'saved' / 'phase8a' / f'{d}_{t}.joblib')
        feats, classes = served['features'], list(served['pipeline'].classes_)
        part = {p: frame[frame.partition == p] for p in ('train', 'val', 'test')}
        X = {p: f[feats].to_numpy(dtype=np.float32) for p, f in part.items()}
        Y = {p: f[label].to_numpy() for p, f in part.items()}
        cands = top_candidates(d, t)
        pv, pt = [], []
        for alg, params, _ in cands:
            xtr, ytr = _limit(X['train'], Y['train'], alg)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                m = make_model(alg, params).fit(xtr, ytr)
            assert list(m.classes_) == classes, (d, t, alg)
            pv.append(m.predict_proba(X['val'])); pt.append(m.predict_proba(X['test']))
        ev, et = np.mean(pv, 0), np.mean(pt, 0)
        cl = np.asarray(classes, dtype=object)
        ens_val, ens_test = cl[ev.argmax(1)], cl[et.argmax(1)]
        srv_val = served['pipeline'].predict(X['val']); srv_test = served['pipeline'].predict(X['test'])
        lab = list(classes)
        row = {'dataset_id': d, 'task': t, 'members': ' + '.join(f'{a} {json.dumps(p)}' for a, p, _ in cands),
               'served_algorithm': served.get('algorithm', ''), 'n_val': len(Y['val']), 'n_test': len(Y['test']),
               'test_groups': int(part['test'].group.nunique()),
               'served_val_macro_f1': mf1(Y['val'], srv_val, lab), 'ensemble_val_macro_f1': mf1(Y['val'], ens_val, lab),
               'served_test_macro_f1': mf1(Y['test'], srv_test, lab), 'ensemble_test_macro_f1': mf1(Y['test'], ens_test, lab)}
        row['test_difference'] = row['ensemble_test_macro_f1'] - row['served_test_macro_f1']
        rows.append(row); print(d, t, {k: round(v, 3) for k, v in row.items() if isinstance(v, float)}, flush=True)
        preds.append(pd.DataFrame({'dataset_id': d, 'task': t, 'group': part['test'].group.to_numpy(), 'y_true': Y['test'],
                                   'served_pred': srv_test, 'ensemble_pred': ens_test}))
    pd.DataFrame(rows).to_csv(OUT / 'expI_ensemble_summary.csv', index=False)
    pd.concat(preds, ignore_index=True).to_csv(OUT / 'expI_ensemble_test_predictions.csv.gz', index=False)


if __name__ == '__main__':
    main()
