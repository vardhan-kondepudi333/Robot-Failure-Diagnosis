"""ME-AD: progressive joint 3 lubricant loss on a Mitsubishi RV-7FM, read only from raw CSV files.

The pickle files and helper scripts in the archive are never loaded or executed.
Labels follow the dataset README: the first 70 cycles are healthy and the last 50 are faulty. Cycles in
between have no label and are used only for a descriptive trend.
Run:  python -m additional_datasets.me_ad
"""
from __future__ import annotations

import collections
import hashlib
import io
import re
import zipfile

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from additional_datasets.evaluation import ARTIFACTS, PROCESSED, ROOT, SEED, run_anomaly, save_audit

DATASET_ID = 'additional_dataset_05'
RAW_ZIP = ROOT / 'data' / 'raw' / DATASET_ID / 'original' / 'ME-AD.zip'
CSV_PATTERN = re.compile(r'^ME-AD/CSV/(\d{4})_CSV/[^/]+\.csv$')
N_JOINTS = 6
CSV_COLUMNS = 36
MOTOR_DIRECTION = np.array([-1, -1, 1, 1, -1, -1], dtype=np.float32)
ACC_THRESHOLD = 200.0
SAFETY_WINDOW = 50
TRIM_SAMPLES = 25
FAMILY_105 = ('1050', '1051', '1052', '1053')
FAMILY_110 = ('1100', '1101', '1102', '1103')
FAMILY_2 = ('2000', '2100', '2200', '2300', '2400', '2500')
FAMILY_3 = ('3000', '3100')
TASKS = {1: (FAMILY_105, FAMILY_105), 2: (FAMILY_105, FAMILY_110), 3: (FAMILY_3, FAMILY_3), 4: (FAMILY_3, FAMILY_2), 5: (FAMILY_105, FAMILY_2), 6: (FAMILY_105, FAMILY_3), 7: (FAMILY_3 + FAMILY_2, FAMILY_3 + FAMILY_2)}
TRAIN_CYCLES, VAL_CYCLES, HEALTHY_TEST_CYCLES = range(0, 20), range(20, 30), range(30, 70)
FAULTY_COUNT = 50
STATS = ('tau_mean', 'tau_std', 'tau_min', 'tau_max', 'tau_rms', 'tau_sign_dq_mean', 'dq_rms', 'ddq_rms')


class SchemaError(ValueError):
    """Raised when a raw CSV file differs from the structure used by the source scripts."""


def feature_names() -> list[str]:
    return [f'joint{j}_{s}' for j in range(1, N_JOINTS + 1) for s in STATS]


def list_recordings(archive: zipfile.ZipFile) -> dict[str, list[str]]:
    """Return CSV members per operation in the same sorted order used by the source scripts."""
    found = collections.defaultdict(list)
    for name in archive.namelist():
        match = CSV_PATTERN.match(name)
        if match:
            found[match.group(1)].append(name)
    return {op: sorted(names) for op, names in sorted(found.items())}


def parse_csv(payload: bytes) -> np.ndarray:
    values = pd.read_csv(io.BytesIO(payload), header=None, dtype=np.float64).to_numpy()
    if values.ndim != 2 or values.shape[1] != CSV_COLUMNS:
        raise SchemaError(f'Expected {CSV_COLUMNS} columns, found shape {values.shape}.')
    return values


def clean_recording(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Remove edge samples and read errors, then return torque, velocity and acceleration."""
    missing = int((~np.isfinite(values[:, :4 * N_JOINTS])).any(axis=1).sum())
    data = values[2:-2]
    keep = np.ones(len(data), dtype=bool)
    keep[:TRIM_SAMPLES], keep[-TRIM_SAMPLES:] = False, False
    corrupted = np.flatnonzero((np.abs(data[:, 2 * N_JOINTS:3 * N_JOINTS]) > ACC_THRESHOLD).any(axis=1) | (~np.isfinite(data[:, :4 * N_JOINTS])).any(axis=1))
    for index in corrupted:
        keep[max(0, index - SAFETY_WINDOW + 1):index + SAFETY_WINDOW] = False
    data = data[keep]
    if len(data) == 0:
        raise SchemaError('No samples remain after cleaning.')
    dq, ddq, tau = data[:, N_JOINTS:2 * N_JOINTS], data[:, 2 * N_JOINTS:3 * N_JOINTS], data[:, 3 * N_JOINTS:4 * N_JOINTS] * MOTOR_DIRECTION
    return tau.astype(np.float32), dq.astype(np.float32), ddq.astype(np.float32), {'missing_rows': missing, 'corrupted_samples': int(corrupted.size), 'rows_kept': int(len(data)), 'rows_raw': int(len(values))}


def extract_features(tau: np.ndarray, dq: np.ndarray, ddq: np.ndarray) -> np.ndarray:
    """Eight statistics for each joint over one cycle. Every joint is treated identically."""
    rms = lambda a: np.sqrt(np.mean(a ** 2, axis=0))
    return np.column_stack([tau.mean(axis=0), tau.std(axis=0), tau.min(axis=0), tau.max(axis=0), rms(tau), np.mean(tau * np.sign(dq), axis=0), rms(dq), rms(ddq)]).ravel().astype(np.float32)


class RecordingStore:
    """Read and cache cleaned cycles from the zip archive without extracting it."""

    def __init__(self, path=RAW_ZIP):
        self.archive = zipfile.ZipFile(path)
        self.recordings = list_recordings(self.archive)
        self.cache, self.audit = {}, []

    def cycle(self, op: str, index: int) -> tuple:
        name = self.recordings[op][index]
        if name not in self.cache:
            payload = self.archive.read(name)
            tau, dq, ddq, info = clean_recording(parse_csv(payload))
            self.cache[name] = (tau, dq, ddq)
            self.audit.append({'operation': op, 'file': name, 'sha1': hashlib.sha1(payload).hexdigest(), **info})
        return self.cache[name]

    def sample(self, ops: tuple, index: int) -> np.ndarray:
        """Concatenate the same cycle position across operations, as the dataset's tasks define."""
        parts = [self.cycle(op, index) for op in ops]
        return extract_features(*(np.concatenate([p[i] for p in parts]) for i in range(3)))

    def faulty_indices(self, op: str) -> range:
        total = len(self.recordings[op])
        return range(total - FAULTY_COUNT, total)


def task_table(store: RecordingStore, task: int) -> pd.DataFrame:
    """Build one official task. Normal validation cycles come from training operations only."""
    train_ops, test_ops = TASKS[task]
    rows = []
    add = lambda partition, ops, index, anomaly, cycle: rows.append({'task': f'official_task_{task}', 'partition': partition, 'cycle_position': cycle, 'group': f'{partition}_{cycle}', 'is_anomaly': anomaly, 'label': 'faulty' if anomaly else 'healthy', **dict(zip(feature_names(), store.sample(ops, index)))})
    for i in TRAIN_CYCLES:
        add('train', train_ops, i, False, i)
    for i in VAL_CYCLES:
        add('val', train_ops, i, False, i)
    for i in HEALTHY_TEST_CYCLES:
        add('test', test_ops, i, False, i)
    for k in range(FAULTY_COUNT):
        parts = [store.cycle(op, store.faulty_indices(op)[k]) for op in test_ops]
        features = extract_features(*(np.concatenate([p[i] for p in parts]) for i in range(3)))
        rows.append({'task': f'official_task_{task}', 'partition': 'test', 'cycle_position': -FAULTY_COUNT + k, 'group': f'test_faulty_{k}', 'is_anomaly': True, 'label': 'faulty', **dict(zip(feature_names(), features))})
    return pd.DataFrame(rows)


def fit_forest(train: np.ndarray):
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), IsolationForest(n_estimators=300, random_state=SEED, n_jobs=-1)).fit(train)


def diagnostics(store: RecordingStore, table: pd.DataFrame, task: int) -> dict:
    """Controls for time drift and for whether the fault is localised to joint 3."""
    names = feature_names()
    train = table[table.partition == 'train']; test = table[table.partition == 'test']
    row = {'task': f'official_task_{task}'}
    for joint in range(1, N_JOINTS + 1):
        columns = [n for n in names if n.startswith(f'joint{joint}_')]
        row[f'joint{joint}_roc_auc'] = float(roc_auc_score(test.is_anomaly, -fit_forest(train[columns].to_numpy()).score_samples(test[columns].to_numpy())))
    model = fit_forest(train[names].to_numpy())
    test_ops = TASKS[task][1]
    early = np.vstack([store.sample(test_ops, i) for i in range(20, 45)]); late = np.vstack([store.sample(test_ops, i) for i in range(45, 70)])
    row['healthy_drift_control_auc'] = float(roc_auc_score(np.r_[np.zeros(len(early)), np.ones(len(late))], -model.score_samples(np.vstack([early, late]))))
    return row


def degradation_trend(store: RecordingStore, bundle: dict, step: int = 25) -> tuple[pd.DataFrame, dict]:
    """Describe the saved Task 1 detector's score over unlabelled intermediate cycles."""
    total = min(len(store.recordings[op]) for op in FAMILY_105)
    rows = []
    for index in range(70, total - FAULTY_COUNT, step):
        parts = [store.cycle(op, index) for op in FAMILY_105]
        x = extract_features(*(np.concatenate([p[i] for p in parts]) for i in range(3)))[None, :]
        rows.append({'cycle_position': index, 'anomaly_score': float(-bundle['detector'].score_samples(bundle['preprocessor'].transform(x))[0])})
        for op in FAMILY_105:
            store.cache.pop(store.recordings[op][index], None)
    trend = pd.DataFrame(rows)
    result = spearmanr(trend.cycle_position, trend.anomaly_score)
    return trend, {'trend_cycles': len(trend), 'spearman_rho': float(result.statistic), 'spearman_p_value': float(result.pvalue)}


def archive_audit(store: RecordingStore) -> dict:
    members = [i for i in store.archive.infolist() if CSV_PATTERN.match(i.filename)]
    keys = collections.Counter((i.CRC, i.file_size) for i in members)
    return {'csv_recordings': len(members), 'operations': len(store.recordings), 'recordings_per_operation': {k: len(v) for k, v in store.recordings.items()}, 'csv_files_sharing_crc_and_size': int(sum(v for v in keys.values() if v > 1)), 'pickle_files_loaded': 0, 'scripts_executed': 0}


def main() -> None:
    store = RecordingStore()
    audit = archive_audit(store)
    tables, rows = [], []
    note = 'Official task operations and labels: train on cycles 1-20, threshold on cycles 21-30 of training operations, test on healthy cycles 31-70 and the last 50 faulty cycles'
    for task in TASKS:
        table = task_table(store, task); tables.append(table)
        results = run_anomaly(DATASET_ID, f'official_task_{task}', table, feature_names(), validation_note=note)
        rows.append(diagnostics(store, table, task))
        print(task, {r['detector']: round(r['roc_auc'], 3) for r in results}, 'drift control', round(rows[-1]['healthy_drift_control_auc'], 3), 'joint3', round(rows[-1]['joint3_roc_auc'], 3))
    out = PROCESSED / DATASET_ID; out.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_parquet(out / 'features.parquet', index=False)
    pd.DataFrame(rows).to_csv(ARTIFACTS / 'me_ad_diagnostics.csv', index=False)
    recordings = pd.DataFrame(store.audit)
    bundle = joblib.load(ROOT / 'models' / 'saved' / 'phase8a' / f'{DATASET_ID}_official_task_1.joblib')
    trend, summary = degradation_trend(store, bundle)
    trend.to_csv(ARTIFACTS / 'me_ad_degradation_trend.csv', index=False)
    audit.update({'recordings_parsed': len(recordings), 'rows_with_missing_values': int(recordings.missing_rows.sum()), 'corrupted_samples_removed': int(recordings.corrupted_samples.sum()), 'median_rows_per_recording': float(recordings.rows_kept.median()), 'duplicate_parsed_recordings': int(recordings.sha1.duplicated().sum()), **summary})
    save_audit(DATASET_ID, audit)
    print(audit)


if __name__ == '__main__':
    main()
