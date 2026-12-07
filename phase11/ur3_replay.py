"""Phase 11 Experiment E: event-level replay of recorded UR3 CobotOps cycles through the frozen models.

Each cycle is replayed row by row in time order (about 1 row per second), as if the data were arriving
live. This is a replay of recorded data, not live monitoring. For each event type (a contiguous run of
positive labels within a cycle):
  event recall   = share of events with at least one positive prediction during the event
  latency        = seconds from event onset to the first positive prediction during the event
  false alarms   = positive-prediction runs that do not overlap any event, per hour of replayed time
Frozen models: grip_lost and protective_stop classifiers, abnormal_state Isolation Forest (q95 threshold).
Scored on validation and on test cycles; the test partition is only scored, nothing is tuned on it.
Run:  python -m phase11.ur3_replay
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'reports' / 'phase11_artifacts'
M = ROOT / 'models' / 'saved' / 'phase8a'
TASKS = {'grip_lost': 'grip_lost', 'protective_stop': 'protective_stop', 'abnormal_state': 'is_anomaly'}


def predictions(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    out = {}
    for task in ('grip_lost', 'protective_stop'):
        b = joblib.load(M / f'additional_dataset_01_{task}.joblib')
        out[task] = (b['pipeline'].predict(frame[b['features']].to_numpy(dtype=np.float32)).astype(int) == 1).astype(int)
    b = joblib.load(M / 'additional_dataset_01_abnormal_state.joblib')
    score = -b['detector'].score_samples(b['preprocessor'].transform(frame[b['features']].to_numpy(dtype=np.float32)))
    out['abnormal_state'] = (score > b['threshold']).astype(int); out['abnormal_state_score'] = score
    return out


def runs(y: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, y, 0]); return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def event_metrics(frame: pd.DataFrame, task: str, pred_col: str) -> tuple[dict, list[dict]]:
    events, alarms, seconds = [], 0, 0.0
    for cycle, g in frame.groupby('cycle', sort=True):
        g = g.sort_values('t'); y = g[TASKS[task]].astype(int).to_numpy(); p = g[pred_col].to_numpy(); t = g.t.to_numpy()
        seconds += float(t[-1] - t[0]) + 1.0
        for s, e in runs(y):
            hit = np.where(p[s:e] == 1)[0]
            events.append({'task': task, 'cycle': cycle, 'onset_s': float(t[s] - t[0]), 'duration_rows': int(e - s), 'detected': bool(len(hit)),
                           'latency_s': float(t[s + hit[0]] - t[s]) if len(hit) else np.nan})
        alarms += sum(1 for s, e in runs(p) if y[s:e].sum() == 0)
    ev = pd.DataFrame(events)
    return {'task': task, 'cycles': int(frame.cycle.nunique()), 'replayed_hours': seconds / 3600, 'events': len(ev), 'events_detected': int(ev.detected.sum()) if len(ev) else 0,
            'event_recall': float(ev.detected.mean()) if len(ev) else np.nan, 'median_latency_s': float(ev.latency_s.median()) if len(ev) else np.nan,
            'p90_latency_s': float(ev.latency_s.quantile(.9)) if ev.latency_s.notna().any() else np.nan, 'false_alarm_runs': int(alarms),
            'false_alarms_per_hour': alarms / (seconds / 3600)}, events


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    u = pd.read_csv(ROOT / 'data' / 'processed' / 'additional_dataset_01' / 'features.csv')
    u['t'] = (pd.to_datetime(u.Timestamp, format='mixed', utc=True) - pd.Timestamp('1970-01-01', tz='UTC')).dt.total_seconds()
    rows, evs = [], []
    for part in ('val', 'test'):
        f = u[u.partition == part].copy()
        for k, v in predictions(f).items():
            f[f'pred_{k}'] = v
        for task in TASKS:
            m, e = event_metrics(f, task, f'pred_{task}'); rows.append({'partition': part, **m}); evs += [{'partition': part, **x} for x in e]
        if part == 'val':
            f[['cycle', 'Timestamp', 't', 'grip_lost', 'protective_stop', 'is_anomaly'] + [c for c in f if c.startswith('pred_')]].to_csv(OUT / 'expE_ur3_val_replay_rows.csv', index=False)
    res = pd.DataFrame(rows); res.to_csv(OUT / 'expE_ur3_replay_event_metrics.csv', index=False); pd.DataFrame(evs).to_csv(OUT / 'expE_ur3_replay_events.csv', index=False)
    print(res.round(3).to_string())


if __name__ == '__main__':
    main()
