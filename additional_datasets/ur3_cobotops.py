"""UR3 CobotOps: one continuous UR3 session sampled about once per second.

Partitions are chronological blocks of whole operation cycles, so future rows never train a model.
Run:  python -m additional_datasets.ur3_cobotops
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd

from additional_datasets.evaluation import PROCESSED, ROOT, run_anomaly, run_classification, save_audit

DATASET_ID = 'additional_dataset_01'
RAW_ZIP = ROOT / 'data' / 'raw' / DATASET_ID / 'original' / 'ur3_cobotops.zip'
CURRENTS = [f'Current_J{i}' for i in range(6)]
SPEEDS = [f'Speed_J{i}' for i in range(6)]
TEMPERATURES = ['Temperature_T0'] + [f'Temperature_J{i}' for i in range(1, 6)]
SIGNALS = CURRENTS + SPEEDS + ['Tool_current']
EXPECTED_COLUMNS = ['Num', 'Timestamp'] + [c for pair in zip(CURRENTS, TEMPERATURES) for c in pair] + SPEEDS + ['Tool_current', 'cycle', 'Robot_ProtectiveStop', 'grip_lost']
WINDOW = 10


class SchemaError(ValueError):
    """Raised when the source file differs from the documented schema."""


def validate_schema(frame: pd.DataFrame) -> None:
    if list(frame.columns) != EXPECTED_COLUMNS:
        raise SchemaError(f'Unexpected columns: {sorted(set(frame.columns) ^ set(EXPECTED_COLUMNS))}.')


def load_raw(path=RAW_ZIP) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        frame = pd.read_excel(io.BytesIO(archive.read('dataset_02052023.xlsx')))
    frame.columns = [str(c).strip() for c in frame.columns]  # The source file spells one column as 'cycle ' with a trailing space.
    validate_schema(frame)
    frame['Timestamp'] = pd.to_datetime(frame['Timestamp'].astype(str).str.strip('"'), utc=True)
    return frame


def clean(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove rows with missing sensor values or labels. Nothing is imputed."""
    required = SIGNALS + ['Robot_ProtectiveStop']
    usable = frame.dropna(subset=required).sort_values('Timestamp').reset_index(drop=True)
    return usable, {'raw_rows': len(frame), 'rows_removed_missing': len(frame) - len(usable), 'exact_duplicates': int(frame.duplicated().sum()), 'duplicate_timestamps': int(frame.Timestamp.duplicated().sum())}


def extract_features(frame: pd.DataFrame, window: int = WINDOW) -> tuple[pd.DataFrame, list[str]]:
    """Current values plus statistics of the current and previous window-1 rows. No future row is used."""
    out, names = {}, []
    for signal in SIGNALS:
        rolling = frame[signal].rolling(window, min_periods=1)
        out[signal] = frame[signal]; out[f'{signal}_roll_mean'] = rolling.mean(); out[f'{signal}_roll_std'] = rolling.std().fillna(0.0)
        names += [signal, f'{signal}_roll_mean', f'{signal}_roll_std']
    return pd.DataFrame(out), names


def assign_partitions(frame: pd.DataFrame, train: float = .6, val: float = .2) -> pd.Series:
    """Assign whole cycles to chronological train, validation and test blocks."""
    cycles = np.sort(frame.cycle.unique())
    a, b = int(len(cycles) * train), int(len(cycles) * (train + val))
    lookup = {c: ('train' if i < a else 'val' if i < b else 'test') for i, c in enumerate(cycles)}
    return frame.cycle.map(lookup)


def build() -> tuple[pd.DataFrame, list[str], dict]:
    usable, audit = clean(load_raw())
    features, names = extract_features(usable)
    table = pd.concat([usable[['Num', 'Timestamp', 'cycle']], features], axis=1)
    table['group'] = usable.cycle.astype(str); table['partition'] = assign_partitions(usable)
    table['grip_lost'] = usable.grip_lost.astype(int); table['protective_stop'] = usable.Robot_ProtectiveStop.astype(int)
    table['is_anomaly'] = (table.grip_lost == 1) | (table.protective_stop == 1)
    return table, names, audit


NOTE = 'Chronological block split of whole cycles (60/20/20); selection on validation; one test evaluation'


def main() -> None:
    table, names, audit = build()
    out = PROCESSED / DATASET_ID; out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / 'features.csv', index=False)
    save_audit(DATASET_ID, audit)
    print(audit); print(table.groupby('partition')[['grip_lost', 'protective_stop', 'is_anomaly']].sum()); print(table.partition.value_counts())
    for task in ('grip_lost', 'protective_stop'):
        try:
            r = run_classification(DATASET_ID, task, table, names, label=task, validation_note=NOTE)
            print(task, r['selected_algorithm'], round(r['val_macro_f1'], 3), round(r['test_macro_f1'], 3), round(r['test_balanced_accuracy'], 3), r['test_roc_auc'], 'baseline', round(r['baseline_majority_macro_f1'], 3))
        except ValueError as exc:
            print(task, 'BLOCKED:', exc)
    for r in run_anomaly(DATASET_ID, 'abnormal_state', table, names, validation_note=NOTE):
        print(r['detector'], {k: round(r[k], 3) for k in ('precision', 'recall', 'f1', 'false_positive_rate', 'roc_auc')})


if __name__ == '__main__':
    main()
