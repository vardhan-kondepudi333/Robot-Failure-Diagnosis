"""Assess whether the datasets can support cross-dataset or cross-robot experiments.

Only UR3 CobotOps and AURSAD share a signal type from the same robot family, so only they receive a
measured distribution-shift analysis. No failure model is transferred, because their failure labels differ.
Run:  python -m additional_datasets.cross_dataset
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from additional_datasets.aursad import CURRENTS as AURSAD_CURRENTS
from additional_datasets.evaluation import ARTIFACTS, PROCESSED, SEED
from additional_datasets.ur3_cobotops import CURRENTS as UR3_CURRENTS

PROFILES = {
    'uci_robot_execution_failures': {'robot': 'Not named in documentation', 'signals': 'Wrist force and torque, uncalibrated counts', 'rate': '15 samples per window', 'labels': 'Post-failure grasp and motion categories'},
    'handover_failure_detection': {'robot': 'Toyota HSR, Kinova Gen3', 'signals': 'Wrist wrench, units undocumented', 'rate': 'Variable, resampled to 100 Hz', 'labels': 'Handover outcomes'},
    'additional_dataset_01': {'robot': 'UR3', 'signals': 'Joint current, speed, tool current', 'rate': 'About 1 Hz', 'labels': 'Grip loss, protective stop'},
    'additional_dataset_02': {'robot': 'Yu-Cobot', 'signals': '130 joint, motor and electrical signals', 'rate': '100 Hz', 'labels': '12 pick-and-place anomaly types'},
    'additional_dataset_03': {'robot': 'KUKA LWR4+', 'signals': 'External joint torque on 7 joints (Nm)', 'rate': '1 kHz', 'labels': 'Collision, intentional contact, free motion'},
    'additional_dataset_04': {'robot': 'UR3e', 'signals': 'Joint current, TCP force and torque, speed, acceleration', 'rate': '100 Hz', 'labels': 'Screwdriving failures'},
    'additional_dataset_05': {'robot': 'Mitsubishi RV-7FM', 'signals': 'Joint velocity, acceleration and motor torque (Nm)', 'rate': 'About 281 Hz', 'labels': 'Healthy and faulty joint 3 lubrication cycles'},
}
EXPERIMENTS = [
    ('Same-robot cross-dataset performance', 'NOT SUPPORTED', 'No two datasets use the same robot. UR3 and UR3e are related models, and their failure labels do not match.'),
    ('Different-robot failure transfer', 'NOT SUPPORTED', 'No failure category is shared between any two robots across these datasets.'),
    ('Sensor-domain difference, UR3 and UR3e joint current', 'COMPLETED', 'Measured on normal operation only, using one instantaneous sample per second.'),
    ('Failure-category compatibility', 'COMPLETED', 'Reviewed across all datasets. No category has a matching definition.'),
    ('Feature distribution shift', 'COMPLETED', 'Measured for the only pair with a shared signal type.'),
    ('Performance degradation across platforms', 'NOT SUPPORTED', 'This needs one failure task with labels on at least two platforms. Handover is the only such task, and Phase 7 already reports that result.'),
]


def load_normal_currents() -> pd.DataFrame:
    ur3 = pd.read_csv(PROCESSED / 'additional_dataset_01' / 'features.csv', usecols=UR3_CURRENTS + ['is_anomaly', 'group'])
    ur3 = ur3[~ur3.is_anomaly].drop(columns='is_anomaly').rename(columns=dict(zip(UR3_CURRENTS, [f'joint_{i}' for i in range(6)])))
    aursad = pd.read_parquet(PROCESSED / 'additional_dataset_04' / 'normal_current_1hz.parquet').rename(columns=dict(zip(AURSAD_CURRENTS, [f'joint_{i}' for i in range(6)])))
    return pd.concat([ur3.assign(domain='UR3 CobotOps', group=lambda d: 'ur3_' + d.group.astype(str)), aursad.assign(domain='AURSAD UR3e', group=lambda d: 'aursad_' + d.group.astype(str))], ignore_index=True)


def channel_shift(frame: pd.DataFrame) -> pd.DataFrame:
    a, b = frame[frame.domain == 'UR3 CobotOps'], frame[frame.domain == 'AURSAD UR3e']
    rows = []
    for column in [f'joint_{i}' for i in range(6)]:
        pooled = frame[column].std()
        rows.append({'channel': column, 'ur3_mean': a[column].mean(), 'aursad_mean': b[column].mean(), 'ur3_std': a[column].std(), 'aursad_std': b[column].std(), 'wasserstein_in_pooled_std': wasserstein_distance(a[column], b[column]) / pooled})
    return pd.DataFrame(rows)


def domain_separability(frame: pd.DataFrame, folds: int = 5) -> dict:
    """Measure how easily the two recordings can be told apart. A value near 0.5 would mean little shift."""
    x, y, groups = frame[[f'joint_{i}' for i in range(6)]].to_numpy(), (frame.domain == 'AURSAD UR3e').to_numpy().astype(int), frame.group.to_numpy()
    scores = []
    for train, test in StratifiedGroupKFold(folds, shuffle=True, random_state=SEED).split(x, y, groups):
        model = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight='balanced', n_jobs=-1, random_state=SEED).fit(x[train], y[train])
        scores.append(roc_auc_score(y[test], model.predict_proba(x[test])[:, 1]))
    return {'domain_auc_mean': float(np.mean(scores)), 'domain_auc_sd': float(np.std(scores)), 'folds': folds, 'ur3_rows': int((y == 0).sum()), 'aursad_rows': int((y == 1).sum())}


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    frame = load_normal_currents()
    shift = channel_shift(frame); shift.to_csv(ARTIFACTS / 'cross_dataset_channel_shift.csv', index=False)
    domain = domain_separability(frame); pd.Series(domain).to_json(ARTIFACTS / 'cross_dataset_domain_separability.json', indent=2)
    pd.DataFrame(EXPERIMENTS, columns=['experiment', 'status', 'reason']).to_csv(ARTIFACTS / 'cross_dataset_experiments.csv', index=False)
    print(shift.round(3).to_string()); print(domain)


if __name__ == '__main__':
    main()
