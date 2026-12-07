"""Read processed data and cached demonstration recordings.

Held-out rule: demonstration and selectable records come only from the training or validation
partition of the task's own Phase 8A split (UCI records are Phase 5 training records, and the two
Handover trials are from the training archive). Test-partition rows are never offered as inputs.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from dashboard.config import DEMO_DATA, ROOT
from dashboard.services import registry_service as reg

PROCESSED = ROOT / 'data' / 'processed'
PERMITTED = ('train', 'val')
LABEL_COLUMN = {('additional_dataset_01', 'grip_lost'): 'grip_lost', ('additional_dataset_01', 'protective_stop'): 'protective_stop',
                ('additional_dataset_01', 'abnormal_state'): 'is_anomaly', ('additional_dataset_02', 'failure_diagnosis_unseen_settings'): 'category_name',
                ('additional_dataset_02', 'anomaly_detection'): 'category_name', ('additional_dataset_03', 'contact_classification'): 'label',
                ('additional_dataset_04', 'screw_failure_diagnosis'): 'label', ('additional_dataset_04', 'anomaly_detection'): 'label'}
ID_COLUMN = {'additional_dataset_01': 'Num', 'additional_dataset_02': 'sample', 'additional_dataset_03': 'window', 'additional_dataset_04': 'sample', 'additional_dataset_05': 'cycle_position'}
CACHE_FOLDERS = {reg.HANDOVER: 'handover', 'additional_dataset_01': 'ur3', 'additional_dataset_02': 'voraus', 'additional_dataset_03': 'kuka',
                 'additional_dataset_04': 'aursad', 'additional_dataset_05': 'me_ad'}


class HeldOutAccessError(RuntimeError):
    """Raised if code tries to offer a test-partition row as an input."""


@lru_cache(maxsize=8)
def processed_table(dataset_id: str) -> pd.DataFrame:
    folder = PROCESSED / dataset_id
    csv, parquet = folder / 'features.csv', folder / 'features.parquet'
    if parquet.exists():
        return pd.read_parquet(parquet)
    if csv.exists():
        return pd.read_csv(csv)
    raise FileNotFoundError(f'Processed data for {dataset_id} is missing ({folder}).')


def audit(dataset_id: str) -> dict:
    path = PROCESSED / dataset_id / 'audit.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def task_partitions(dataset_id: str, task: str) -> pd.DataFrame:
    """Processed rows with the partition used by this task's own Phase 8A evaluation."""
    table = processed_table(dataset_id)
    if dataset_id == 'additional_dataset_02' and task == 'failure_diagnosis_unseen_settings':
        from additional_datasets.voraus_ad import held_out_setting_partitions
        table, _ = held_out_setting_partitions(table)
    elif dataset_id == 'additional_dataset_05':
        table = table[table.task == task]
    return table


def permitted_rows(dataset_id: str, task: str) -> pd.DataFrame:
    table = task_partitions(dataset_id, task)
    rows = table[table.partition.isin(PERMITTED)].copy()
    if not set(rows.partition) <= set(PERMITTED):
        raise HeldOutAccessError('Test rows must not be offered as inputs.')
    label = LABEL_COLUMN.get((dataset_id, task), 'label')
    rows['record_label'] = rows[label].astype(str) if label in rows else ''
    if label == 'is_anomaly':
        rows['record_label'] = np.where(rows[label].astype(bool), 'abnormal', 'normal')
    rows['record_id'] = rows[ID_COLUMN[dataset_id]].astype(str)
    if dataset_id == 'additional_dataset_03':  # window numbers restart in each class file
        rows['record_id'] = rows['label'].astype(str) + '_window_' + rows['record_id']
    if rows.record_id.duplicated().any():
        raise ValueError(f'Record identifiers are not unique for {dataset_id}/{task}.')
    return rows


# ---------------------------------------------------------------------------------------------
# Records offered on the prediction pages
# ---------------------------------------------------------------------------------------------
def records(dataset_id: str, task: str) -> pd.DataFrame:
    """Selectable permitted records: record_id, partition, record_label (and features for Phase 8A)."""
    if dataset_id == reg.UCI:
        from preprocessing.phase5_dataset import load_task
        data = load_task(task)
        return pd.DataFrame({'record_id': data.record_ids, 'partition': 'Phase 5 training record', 'record_label': data.labels, 'index': np.arange(len(data.labels))})
    if dataset_id == reg.HANDOVER:
        index = handover_index()
        return pd.DataFrame([{'record_id': s['sample_id'], 'partition': 'training (sample archive)', 'record_label': s['label'], 'robot': s['robot'], 'task': s['task']} for s in index['samples']])
    return permitted_rows(dataset_id, task)


def demo_records(dataset_id: str, task: str, per_class: int = 1) -> pd.DataFrame:
    """One record per class, preferring validation records (never used for fitting)."""
    table = records(dataset_id, task)
    if dataset_id in (reg.UCI, reg.HANDOVER):
        return table.groupby('record_label', sort=True).head(per_class)
    order = table.assign(_p=(table.partition != 'val').astype(int)).sort_values(['_p', 'record_id'])
    return order.groupby('record_label', sort=True).head(per_class).drop(columns='_p')


def observation(dataset_id: str, task: str, record_id: str, features: list[str] | None = None):
    """Return the model input of a permitted record."""
    if dataset_id == reg.UCI:
        from preprocessing.phase5_dataset import load_task
        data = load_task(task)
        position = int(np.flatnonzero(data.record_ids == record_id)[0])
        return data.matrices[position].tolist()
    if dataset_id == reg.HANDOVER:
        frame = handover_signal(record_id)
        return {'timestamps': frame['timestamp_s'].tolist(), 'wrench': frame[['Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz']].to_numpy().tolist()}
    rows = records(dataset_id, task)
    row = rows[rows.record_id == str(record_id)]
    if row.empty:
        raise HeldOutAccessError(f'Record {record_id} is not a permitted training or validation record for {task}.')
    row = row.iloc[0]
    return {f: float(row[f]) for f in features}


# ---------------------------------------------------------------------------------------------
# Raw-signal cache for the visualisation page
# ---------------------------------------------------------------------------------------------
def cache_index(dataset_id: str) -> dict | None:
    folder = CACHE_FOLDERS.get(dataset_id)
    path = DEMO_DATA / folder / 'index.json' if folder else None
    return json.loads(path.read_text(encoding='utf-8')) if path and path.exists() else None


def handover_index() -> dict:
    index = cache_index(reg.HANDOVER)
    if index is None:
        raise FileNotFoundError('Handover demonstration trials are missing. Run: python -m dashboard.build_demo_cache handover')
    return index


@lru_cache(maxsize=4)
def handover_signal(trial: str) -> pd.DataFrame:
    return pd.read_csv(DEMO_DATA / 'handover' / f'{trial}.csv')


@lru_cache(maxsize=8)
def cached_signals(dataset_id: str) -> pd.DataFrame:
    folder = CACHE_FOLDERS[dataset_id]
    return pd.read_parquet(DEMO_DATA / folder / 'signals.parquet')


def signal_samples(dataset_id: str) -> list[dict]:
    """Recordings available for plotting, with their partition and label."""
    if dataset_id == reg.UCI:
        out = []
        for task in ('LP1', 'LP2', 'LP3', 'LP4', 'LP5'):
            from preprocessing.phase5_dataset import load_task
            data = load_task(task)
            out += [{'sample_id': f'{task}:{r}', 'partition': 'Phase 5 training record', 'label': f'{task} {l}', 'rows': 15} for r, l in zip(data.record_ids, data.labels)]
        return out
    index = cache_index(dataset_id)
    return index['samples'] if index else []


def signal_frame(dataset_id: str, sample_id) -> tuple[pd.DataFrame, str, list[str], dict]:
    """Return (frame, time column, channels, index metadata) for one recording."""
    if dataset_id == reg.UCI:
        from preprocessing.phase5_dataset import load_task
        task, record = str(sample_id).split(':', 1)
        data = load_task(task)
        matrix = data.matrices[int(np.flatnonzero(data.record_ids == record)[0])]
        frame = pd.DataFrame(matrix, columns=['Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz'])
        frame.insert(0, 'time_step', np.arange(1, 16))
        meta = {'time_unit': 'time step (the sampling interval is not documented)', 'units': 'Uncalibrated force and torque sensor counts.'}
        return frame, 'time_step', ['Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz'], meta
    index = cache_index(dataset_id)
    if index is None:
        raise FileNotFoundError(f'No cached recordings for {dataset_id}. Run: python -m dashboard.build_demo_cache')
    if dataset_id == reg.HANDOVER:
        return handover_signal(str(sample_id)), index['time_column'], index['channels'], index
    data = cached_signals(dataset_id)
    if dataset_id == 'additional_dataset_01':
        frame = data[data.cycle == int(str(sample_id).replace('cycle_', ''))].reset_index(drop=True)
    else:
        key = type(data['sample_id'].iloc[0])(sample_id) if not isinstance(data['sample_id'].iloc[0], str) else str(sample_id)
        frame = data[data.sample_id == key].reset_index(drop=True)
    return frame, index['time_column'], index['channels'], index


# ---------------------------------------------------------------------------------------------
# Dataset explorer summaries (no per-row test labels are exposed)
# ---------------------------------------------------------------------------------------------
def explorer_summary(dataset_id: str) -> dict:
    if dataset_id == reg.UCI:
        from preprocessing.phase5_dataset import load_task
        dist = []
        for task in ('LP1', 'LP2', 'LP3', 'LP4', 'LP5'):
            data = load_task(task)
            counts = pd.Series(data.labels).value_counts()
            dist += [{'task': task, 'class': c, 'records': int(n)} for c, n in counts.items()]
        return {'class_distribution': pd.DataFrame(dist), 'note': 'UCI models were evaluated with repeated nested group-aware cross-validation; there is no separate held-out test partition.',
                'feature_names': ['Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz'] , 'structure': '15 time steps x 6 channels per record (90 values)'}
    if dataset_id == reg.HANDOVER:
        frames = {p: pd.read_csv(PROCESSED / 'handover' / f'{p}_features.csv', usecols=['partition', 'robot', 'task', 'outcome']) for p in ('training', 'val', 'test')}
        rows = []
        for p, f in frames.items():
            if p == 'test':
                rows += [{'partition': 'test', 'robot': r, 'class': 'held out (labels not shown)', 'records': int(n)} for r, n in f.robot.value_counts().items()]
            else:
                rows += [{'partition': p, 'robot': r, 'class': str(o), 'records': int(n)} for (r, o), n in f.groupby(['robot', 'outcome']).size().items()]
        from handover.feature_extraction import feature_names
        return {'class_distribution': pd.DataFrame(rows), 'note': 'Outcome codes: 0 success, 1 no approach, 2 no grasp (R2H) / no release (H2R), 3 drop. Test labels are not shown.',
                'feature_names': feature_names(), 'structure': 'Variable-length six-channel wrench recordings with timestamps; 130 model features after Phase 7 exclusions.'}
    table = processed_table(dataset_id)
    numeric = [c for c in table.columns if pd.api.types.is_float_dtype(table[c])]
    tasks = reg.dataset(dataset_id).tasks
    rows = []
    for t in tasks:
        part = task_partitions(dataset_id, t.task)
        label = LABEL_COLUMN.get((dataset_id, t.task), 'label')
        for p in ('train', 'val'):
            sub = part[part.partition == p]
            for c, n in sub[label].astype(str).value_counts().items():
                rows.append({'task': t.task, 'partition': p, 'class': c, 'records': int(n)})
        rows.append({'task': t.task, 'partition': 'test', 'class': 'held out (labels not shown)', 'records': int((part.partition == 'test').sum())})
    return {'class_distribution': pd.DataFrame(rows), 'feature_names': numeric, 'missing_values': int(table[numeric].isna().sum().sum()),
            'rows': len(table), 'structure': f'{len(table)} processed rows x {len(numeric)} numeric features', 'note': 'Test-partition class counts are not shown per class.'}
