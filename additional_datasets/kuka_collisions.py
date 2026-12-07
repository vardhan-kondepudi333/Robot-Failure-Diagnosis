"""KUKA LWR4+ joint torque windows: free motion, accidental collision and intentional contact.

Contacts always start at the same position in each window, so features ignore position within the window.
The source has no sequence identifiers. Consecutive blocks of windows are kept together in one partition.
Run:  python -m additional_datasets.kuka_collisions
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from additional_datasets.evaluation import PROCESSED, ROOT, run_classification, save_audit

DATASET_ID = 'additional_dataset_03'
RAW_DIR = ROOT / 'data' / 'raw' / DATASET_ID / 'original'
CLASSES = {'fre': 'free_motion', 'cls': 'accidental_collision', 'ctc': 'intentional_contact'}
EXPECTED_WINDOWS = {'fre': 14098, 'cls': 6960, 'ctc': 7583}
JOINTS = tuple(range(1, 8))
WINDOW_SAMPLES = 1024
STATS = ('mean', 'std', 'min', 'max', 'rms', 'range', 'diff_std', 'diff_peak')
BLOCK_SIZE = 50


class SchemaError(ValueError):
    """Raised when a window does not have the documented length."""


def feature_names() -> list[str]:
    return [f'joint{j}_{s}' for j in JOINTS for s in STATS]


def window_features(window: np.ndarray) -> np.ndarray:
    """Position-invariant statistics of one joint torque window in Nm."""
    if window.size != WINDOW_SAMPLES:
        raise SchemaError(f'Expected {WINDOW_SAMPLES} samples, got {window.size}.')
    if not np.isfinite(window).all():
        raise SchemaError('Window contains missing or non-finite values.')
    diff = np.diff(window)
    return np.array([window.mean(), window.std(), window.min(), window.max(), np.sqrt(np.mean(window ** 2)), np.ptp(window), diff.std(), np.abs(diff).max()], dtype=np.float32)


def parse_line(line: str) -> np.ndarray:
    return np.array(line.strip().rstrip(',').replace(',', ' ').split(), dtype=np.float64)


def read_class(prefix: str, raw_dir=RAW_DIR) -> tuple[np.ndarray, list[str]]:
    """Read all joints of a class in step, returning features and a content hash per window."""
    handles = [(raw_dir / f'{prefix}-joint-{j}.csv').open('r', encoding='utf-8') for j in JOINTS]
    rows, hashes = [], []
    try:
        for lines in zip(*handles):
            windows = [parse_line(line) for line in lines]
            rows.append(np.concatenate([window_features(w) for w in windows]))
            hashes.append(hashlib.sha1(np.concatenate(windows).tobytes()).hexdigest())
    finally:
        for handle in handles:
            handle.close()
    return np.vstack(rows), hashes


def assign_blocks(count: int, prefix: str, block_size: int = BLOCK_SIZE) -> pd.DataFrame:
    """Keep file order: earliest 60% train, next 20% validation, last 20% test, in whole blocks."""
    blocks = np.arange(count) // block_size
    total = blocks.max() + 1
    a, b = int(total * .6), int(total * .8)
    partition = np.select([blocks < a, blocks < b], ['train', 'val'], default='test')
    return pd.DataFrame({'group': [f'{prefix}_{v}' for v in blocks], 'partition': partition})


def build(raw_dir=RAW_DIR) -> tuple[pd.DataFrame, list[str], dict]:
    names, frames, audit = feature_names(), [], {}
    for prefix, label in CLASSES.items():
        values, hashes = read_class(prefix, raw_dir)
        if len(values) != EXPECTED_WINDOWS[prefix]:
            raise SchemaError(f'{prefix}: expected {EXPECTED_WINDOWS[prefix]} windows, found {len(values)}.')
        frame = pd.DataFrame(values, columns=names)
        frame['label'], frame['window'], frame['content_hash'] = label, np.arange(len(values)), hashes
        frames.append(pd.concat([frame, assign_blocks(len(values), prefix)], axis=1))
    table = pd.concat(frames, ignore_index=True)
    duplicated = table.content_hash.duplicated(keep=False)
    audit = {'windows': len(table), 'duplicate_windows': int(duplicated.sum()), 'windows_with_conflicting_labels': int(table[duplicated].groupby('content_hash').label.nunique().gt(1).sum())}
    table = table.drop_duplicates('content_hash', keep='first').reset_index(drop=True)
    audit['windows_after_duplicate_removal'] = len(table)
    return table, names, audit


def main() -> None:
    table, names, audit = build()
    out = PROCESSED / DATASET_ID; out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / 'features.parquet', index=False)
    save_audit(DATASET_ID, audit)
    print(audit); print(table.groupby(['partition', 'label']).size().to_dict())
    r = run_classification(DATASET_ID, 'contact_classification', table, names, validation_note=f'File-order blocks of {BLOCK_SIZE} windows (60/20/20 per class); selection on validation; one test evaluation')
    print(r['selected_algorithm'], round(r['val_macro_f1'], 3), round(r['test_macro_f1'], 3), round(r['test_accuracy'], 3), r['test_roc_auc'], 'baseline', round(r['baseline_majority_macro_f1'], 3))


if __name__ == '__main__':
    main()
