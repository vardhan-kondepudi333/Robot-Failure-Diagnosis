"""AURSAD: tightening-phase screwdriving diagnosis on a UR3e.

Loosening samples (label 5) are not failures, and damaged plate thread (label 4) has only three samples.
Screwdriver registers, commanded values, temperatures, timestamps and sample length are not model inputs.
Run:  python -m additional_datasets.aursad
"""
from __future__ import annotations

import hashlib

import h5py
import numpy as np
import pandas as pd

from additional_datasets.evaluation import PROCESSED, ROOT, run_anomaly, run_classification, save_audit

DATASET_ID = 'additional_dataset_04'
RAW_FILE = ROOT / 'data' / 'raw' / DATASET_ID / 'original' / 'AURSAD.h5'
LABELS = {0: 'normal', 1: 'damaged_screw', 2: 'extra_component', 3: 'missing_screw'}
UNSUPPORTED_LABELS = {4: 'damaged_plate_thread', 5: 'loosening_motion'}
CURRENTS = [f'actual_current_{i}' for i in range(6)]
SIGNALS = CURRENTS + [f'actual_TCP_force_{i}' for i in range(6)] + [f'actual_qd_{i}' for i in range(6)] + [f'actual_tool_accelerometer_{i}' for i in range(3)]
CHUNK_ROWS = 300_000
BLOCK_SIZE = 10
SNAPSHOT_EVERY = 100


class SchemaError(ValueError):
    """Raised when the HDF5 file differs from the documented structure."""


def feature_names() -> list[str]:
    return [f'{s}_{stat}' for s in SIGNALS for stat in ('mean', 'std', 'min', 'max', 'rms')]


def summarise(values: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Return per-sample mean, standard deviation, minimum, maximum and RMS for one signal."""
    grouped = pd.Series(values).groupby(samples, sort=True)
    return np.column_stack([grouped.mean(), grouped.std(ddof=0), grouped.min(), grouped.max(), (pd.Series(values ** 2).groupby(samples, sort=True).mean()) ** .5])


def read_tightening_rows(path=RAW_FILE) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    with h5py.File(path, 'r') as file:
        group = file['complete_data']
        float_items = [x.decode() for x in group['block1_items'][()]]
        int_items = [x.decode() for x in group['block2_items'][()]]
        missing = set(SIGNALS) - set(float_items)
        if missing or 'label' not in int_items or [x.decode() for x in group['block3_items'][()]] != ['sample_nr']:
            raise SchemaError(f'AURSAD columns differ from the documented schema: {sorted(missing)}.')
        columns, label_column = [float_items.index(s) for s in SIGNALS], int_items.index('label')
        total = group['block1_values'].shape[0]
        values, samples, labels, nan_rows = [], [], [], 0
        for start in range(0, total, CHUNK_ROWS):
            stop = min(start + CHUNK_ROWS, total)
            label = group['block2_values'][start:stop, label_column]
            keep = np.isin(label, list(LABELS))
            block = group['block1_values'][start:stop][:, columns][keep].astype(np.float32)
            nan_rows += int((~np.isfinite(block)).any(axis=1).sum())
            values.append(block); samples.append(group['block3_values'][start:stop, 0][keep]); labels.append(label[keep])
    return np.vstack(values), np.concatenate(samples), np.concatenate(labels), {'raw_rows': int(total), 'tightening_rows_used': int(sum(map(len, samples))), 'rows_with_missing_values': nan_rows}


def label_counts(path=RAW_FILE) -> dict:
    with h5py.File(path, 'r') as file:
        group = file['complete_data']
        column = [x.decode() for x in group['block2_items'][()]].index('label')
        total = group['block2_values'].shape[0]
        sample = group['block3_values'][:, 0]
        label = np.concatenate([group['block2_values'][s:s + CHUNK_ROWS, column] for s in range(0, total, CHUNK_ROWS)])
    series = pd.DataFrame({'sample': sample, 'label': label}).groupby('sample').label.first().value_counts().sort_index()
    return {str(k): int(v) for k, v in series.items()}


def assign_blocks(table: pd.DataFrame) -> pd.DataFrame:
    """Per class, the earliest 60% train, the next 20% validate and the last 20% test, in consecutive blocks."""
    table = table.sort_values('sample').reset_index(drop=True)
    table['partition'], table['group'] = '', ''
    for label, part in table.groupby('label'):
        blocks = np.arange(len(part)) // BLOCK_SIZE
        total = blocks.max() + 1
        a, b = int(total * .6), int(total * .8)
        table.loc[part.index, 'partition'] = np.select([blocks < a, blocks < b], ['train', 'val'], default='test')
        table.loc[part.index, 'group'] = [f'{label}_{v}' for v in blocks]
    return table


def recording_hashes(values: np.ndarray, samples: np.ndarray) -> pd.Series:
    """Hash the raw signals of each recording. Samples must already be sorted."""
    starts = np.r_[0, np.flatnonzero(np.diff(samples)) + 1]
    return pd.Series([hashlib.sha1(block.tobytes()).hexdigest() for block in np.split(values, starts[1:])], index=samples[starts])


def remove_duplicate_recordings(table: pd.DataFrame, hashes: pd.Series) -> tuple[pd.DataFrame, dict]:
    """Drop every copy whose labels conflict, then keep the first copy of each remaining recording."""
    frame = table.assign(content_hash=table['sample'].map(hashes))
    conflict = frame.groupby('content_hash').label.transform('nunique') > 1
    repeated = frame.content_hash.duplicated(keep=False)
    kept = frame[~conflict].drop_duplicates('content_hash', keep='first').reset_index(drop=True)
    return kept, {'recordings_before_duplicate_removal': len(frame), 'recordings_in_exact_duplicate_pairs': int(repeated.sum()), 'duplicate_pairs_with_conflicting_labels': int(frame[conflict].content_hash.nunique()),
                  'recordings_removed_conflicting_labels': int(conflict.sum()), 'recordings_removed_redundant_copies': int(len(frame) - conflict.sum() - len(kept)), 'recordings_after_duplicate_removal': len(kept)}


def recording_runs(table: pd.DataFrame) -> dict:
    ordered = table.sort_values('sample')
    runs = (ordered.label != ordered.label.shift()).cumsum()
    return {k: int(v) for k, v in ordered.groupby('label').apply(lambda p: runs[p.index].nunique(), include_groups=False).items()}


def build(path=RAW_FILE) -> tuple[pd.DataFrame, list[str], dict, pd.DataFrame]:
    values, samples, labels, audit = read_tightening_rows(path)
    order = np.argsort(samples, kind='stable')
    values, samples, labels = values[order], samples[order], labels[order]
    names = feature_names()
    table = pd.DataFrame(np.hstack([summarise(values[:, i], samples) for i in range(values.shape[1])]).astype(np.float32), columns=names)
    first = pd.DataFrame({'sample': samples, 'code': labels}).groupby('sample', sort=True).agg(code=('code', 'first'), rows=('code', 'size'), codes=('code', 'nunique'))
    if (first.codes != 1).any():
        raise SchemaError('A sample has more than one label.')
    table.insert(0, 'sample', first.index.to_numpy()); table.insert(1, 'label', first.code.map(LABELS).to_numpy()); table['recording_rows'] = first.rows.to_numpy()
    table, duplicate_audit = remove_duplicate_recordings(table, recording_hashes(values, samples))
    audit.update(duplicate_audit)
    table['is_anomaly'] = table.label != 'normal'
    normal = np.isin(samples, table.loc[~table.is_anomaly, 'sample'])
    position = pd.Series(samples).groupby(samples).cumcount().to_numpy()
    mask = normal & (position % SNAPSHOT_EVERY == 0)
    snapshot = pd.DataFrame(values[mask, :6], columns=CURRENTS).assign(group=samples[mask])
    audit.update({'samples_used': len(table), 'duplicate_feature_rows': int(table[names].duplicated().sum()), 'recording_runs_by_class': recording_runs(table), 'median_samples_per_recording': float(first.rows.median())})
    return assign_blocks(table), names, audit, snapshot


def main() -> None:
    table, names, audit, snapshot = build()
    audit['samples_by_source_label'] = label_counts()
    out = PROCESSED / DATASET_ID; out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / 'features.parquet', index=False); snapshot.to_parquet(out / 'normal_current_1hz.parquet', index=False)
    save_audit(DATASET_ID, audit)
    print(audit); print(table.groupby(['partition', 'label']).size().to_dict())
    note = f'Chronological blocks of {BLOCK_SIZE} consecutive samples per class (60/20/20); selection on validation; one test evaluation'
    r = run_classification(DATASET_ID, 'screw_failure_diagnosis', table, names, validation_note=note)
    print(r['selected_algorithm'], round(r['val_macro_f1'], 3), round(r['test_macro_f1'], 3), round(r['test_accuracy'], 3), r['test_roc_auc'], 'baseline', round(r['baseline_majority_macro_f1'], 3))
    for r in run_anomaly(DATASET_ID, 'anomaly_detection', table, names, validation_note=note, type_column='label'):
        print(r['detector'], {k: round(r[k], 3) for k in ('precision', 'recall', 'f1', 'false_positive_rate', 'roc_auc', 'mean_auroc_across_anomaly_types')})


if __name__ == '__main__':
    main()
