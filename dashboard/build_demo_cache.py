"""Build the small raw-signal cache used by the Sensor Visualisation page.

Run once from the project root:
    python -m dashboard.build_demo_cache            # every dataset
    python -m dashboard.build_demo_cache kuka ur3   # selected datasets

Rules:
* Only recordings from the training or validation partition of an existing Phase 8A split are copied.
  Test-partition recordings are never written to the cache.
* Values are copied unchanged from the raw source files. Nothing is resampled, scaled or synthesised.
* Each dataset is read with the reader in its own Phase 8A module, so no dataset uses another's parsing.
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CACHE = ROOT / 'dashboard' / 'demo_data'
PROCESSED = ROOT / 'data' / 'processed'
PERMITTED = ('train', 'val')


def _write_index(name: str, payload: dict) -> None:
    folder = CACHE / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'index.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')


def _assert_permitted(partitions) -> None:
    bad = sorted(set(partitions) - set(PERMITTED))
    if bad:
        raise RuntimeError(f'Refusing to cache recordings from partitions {bad}.')


def build_handover() -> None:
    """The two trials of sample_training_set.tar.gz (training partition)."""
    from handover.dataset_loader import HandoverDataset
    from handover.feature_extraction import CHANNELS
    from handover.label_parser import OUTCOME_NAMES
    dataset = HandoverDataset(ROOT)
    labels = dataset.partition_labels('training')
    samples = []
    for trial in ('trial0000', 'trial0002'):
        data = dataset.load_training_sample(trial)
        frame = pd.DataFrame(np.asarray(data['wrench'], dtype=np.float64), columns=list(CHANNELS))
        frame.insert(0, 'timestamp_s', np.asarray(data['timestamps'], dtype=np.float64))
        (CACHE / 'handover').mkdir(parents=True, exist_ok=True)
        frame.to_csv(CACHE / 'handover' / f'{trial}.csv', index=False)
        record = labels[trial]
        samples.append({'sample_id': trial, 'file': f'{trial}.csv', 'partition': 'training', 'robot': record.robot, 'task': record.task,
                        'label': OUTCOME_NAMES[record.task][record.outcome], 'rows': len(frame)})
    _write_index('handover', {'dataset_id': 'handover_failure_detection', 'source': 'sample_training_set.tar.gz (training partition)',
                              'time_column': 'timestamp_s', 'time_unit': 's (recorded timestamps)', 'channels': list(CHANNELS),
                              'units': 'Wrench units are not stated in the datasheet (WU).', 'samples': samples})


def build_ur3() -> None:
    """Raw rows of training and validation cycles only."""
    from additional_datasets import ur3_cobotops as ur3
    usable, _ = ur3.clean(ur3.load_raw())
    usable = usable.assign(partition=ur3.assign_partitions(usable).to_numpy())
    keep = usable[usable.partition.isin(PERMITTED)].copy()
    _assert_permitted(keep.partition)
    keep['time_s'] = (keep.Timestamp - keep.Timestamp.iloc[0]).dt.total_seconds()
    cols = ['time_s', 'cycle', 'partition'] + ur3.SIGNALS + ['grip_lost', 'Robot_ProtectiveStop']
    out = keep[cols].reset_index(drop=True)
    (CACHE / 'ur3').mkdir(parents=True, exist_ok=True)
    out.to_parquet(CACHE / 'ur3' / 'signals.parquet', index=False)
    cycles = out.groupby('cycle').agg(partition=('partition', 'first'), rows=('time_s', 'size'), grip_lost=('grip_lost', 'max'), protective_stop=('Robot_ProtectiveStop', 'max')).reset_index()
    samples = [{'sample_id': f'cycle_{int(r.cycle)}', 'cycle': int(r.cycle), 'partition': r.partition, 'rows': int(r.rows),
                'label': 'event in cycle' if (r.grip_lost or r.protective_stop) else 'no event flag in cycle'} for r in cycles.itertuples()]
    _write_index('ur3', {'dataset_id': 'additional_dataset_01', 'source': 'ur3_cobotops.zip, training and validation cycles',
                         'time_column': 'time_s', 'time_unit': 's from the first cached row (source timestamps, about 1 Hz)', 'channels': ur3.SIGNALS,
                         'units': 'Units are not documented by the source.', 'samples': samples})


def build_kuka(per_class: int = 4) -> None:
    """The first windows of each class file. File-order blocks put these in the training partition."""
    from additional_datasets import kuka_collisions as kuka
    table = pd.read_parquet(PROCESSED / 'additional_dataset_03' / 'features.parquet', columns=['label', 'window', 'partition'])
    rows, samples = [], []
    for prefix, label in kuka.CLASSES.items():
        wanted = table[(table.label == label) & table.partition.isin(PERMITTED)].sort_values('window').window.head(per_class).tolist()
        _assert_permitted(table[(table.label == label) & table.window.isin(wanted)].partition)
        handles = [(kuka.RAW_DIR / f'{prefix}-joint-{j}.csv').open('r', encoding='utf-8') for j in kuka.JOINTS]
        try:
            for index, lines in enumerate(zip(*handles)):
                if index > max(wanted):
                    break
                if index in wanted:
                    windows = np.column_stack([kuka.parse_line(line) for line in lines])
                    frame = pd.DataFrame(windows, columns=[f'joint{j}' for j in kuka.JOINTS])
                    frame.insert(0, 'time_ms', np.arange(len(frame), dtype=np.float64))
                    frame.insert(0, 'sample_id', f'{prefix}_{index}')
                    rows.append(frame)
                    part = table[(table.label == label) & (table.window == index)].partition.iloc[0]
                    samples.append({'sample_id': f'{prefix}_{index}', 'partition': part, 'label': label, 'rows': len(frame)})
        finally:
            for handle in handles:
                handle.close()
    (CACHE / 'kuka').mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_parquet(CACHE / 'kuka' / 'signals.parquet', index=False)
    _write_index('kuka', {'dataset_id': 'additional_dataset_03', 'source': 'cls/ctc/fre joint CSV files, training partition windows',
                          'time_column': 'time_ms', 'time_unit': 'ms (1 kHz, as documented by the source)', 'channels': [f'joint{j}' for j in kuka.JOINTS],
                          'units': 'External joint torque in Nm, as documented by the source.', 'samples': samples})


VORAUS_CHUNK = 20


def _voraus_picks(normal: int = 3) -> pd.DataFrame:
    from additional_datasets import voraus_ad as voraus
    table = pd.read_parquet(PROCESSED / 'additional_dataset_02' / 'features.parquet', columns=['sample', 'setting', 'category', 'category_name', 'is_anomaly', 'partition'])
    picks = table[(table.partition == 'train') & ~table.is_anomaly].sort_values('sample').head(normal).assign(source_partition='anomaly task: train')
    strict, _ = voraus.held_out_setting_partitions(table)
    faults = strict[(strict.partition == 'train') & strict.is_anomaly].sort_values('sample').groupby('category_name').head(1).assign(source_partition='diagnosis task: train')
    picks = pd.concat([picks, faults])
    _assert_permitted(set(picks.source_partition.str.split(': ').str[1]))
    return picks


def build_voraus_part(part: int) -> None:
    """Read one block of signal columns (the raw file is large, so it is read in column blocks)."""
    import pyarrow.parquet as pq
    from additional_datasets import voraus_ad as voraus
    picks, signals = _voraus_picks(), voraus.signal_columns()
    block = signals[part * VORAUS_CHUNK:(part + 1) * VORAUS_CHUNK]
    if not block:
        return
    columns = (['time', 'sample'] if part == 0 else []) + block
    rows = pq.read_table(voraus.RAW_FILE, columns=['sample']).column(0).to_numpy()
    mask = np.isin(rows, [int(s) for s in picks['sample']])
    data = pq.read_table(voraus.RAW_FILE, columns=columns).to_pandas()[mask]
    data[block] = data[block].astype(np.float32)
    (CACHE / 'voraus').mkdir(parents=True, exist_ok=True)
    data.reset_index(drop=True).to_parquet(CACHE / 'voraus' / f'_part_{part:02d}.parquet', index=False)


def build_voraus() -> None:
    """Normal samples from the official training setting and one anomalous sample per class from the
    held-out-settings diagnosis training partition."""
    from additional_datasets import voraus_ad as voraus
    picks, signals = _voraus_picks(), voraus.signal_columns()
    parts = range((len(signals) + VORAUS_CHUNK - 1) // VORAUS_CHUNK)
    for part in parts:
        if not (CACHE / 'voraus' / f'_part_{part:02d}.parquet').exists():
            build_voraus_part(part)
    data = pd.concat([pd.read_parquet(CACHE / 'voraus' / f'_part_{p:02d}.parquet') for p in parts], axis=1).rename(columns={'sample': 'sample_id'})
    data.to_parquet(CACHE / 'voraus' / 'signals.parquet', index=False)
    for part in parts:
        try:
            (CACHE / 'voraus' / f'_part_{part:02d}.parquet').unlink()
        except OSError:
            pass  # Temporary block files may be removed by hand when deletion is not permitted.
    samples = [{'sample_id': int(r.sample), 'partition': r.source_partition, 'label': r.category_name, 'setting': int(r.setting), 'rows': int((data['sample_id'] == r.sample).sum())} for r in picks.itertuples()]
    _write_index('voraus', {'dataset_id': 'additional_dataset_02', 'source': 'voraus-ad-dataset-100hz.parquet',
                            'time_column': 'time', 'time_unit': 's (source time column; 100 Hz file)', 'channels': signals,
                            'units': 'Published per signal: rad, rad/s, rad/s2, Nm, A, V, W, kg m2.',
                            'note': 'Anomalous samples come from the training partition of the held-out-settings diagnosis split. They belong to the test set of the separate anomaly-detection task.',
                            'samples': samples})


def build_aursad(normal: int = 2) -> None:
    """Training-partition recordings: two normal and one per fault class."""
    import h5py
    from additional_datasets import aursad
    table = pd.read_parquet(PROCESSED / 'additional_dataset_04' / 'features.parquet', columns=['sample', 'label', 'partition'])
    train = table[table.partition == 'train'].sort_values('sample')
    picks = pd.concat([train[train.label == 'normal'].head(normal), train[train.label != 'normal'].groupby('label').head(1)])
    _assert_permitted(picks.partition)
    wanted = set(int(s) for s in picks['sample'])
    with h5py.File(aursad.RAW_FILE, 'r') as file:
        group = file['complete_data']
        items = [x.decode() for x in group['block1_items'][()]]
        columns = [items.index(s) for s in aursad.SIGNALS]
        sample_nr = group['block3_values'][:, 0]
        frames = []
        for s in sorted(wanted):
            idx = np.flatnonzero(sample_nr == s)
            block = group['block1_values'][idx.min():idx.max() + 1][:, columns].astype(np.float32)
            frame = pd.DataFrame(block, columns=aursad.SIGNALS)
            frame.insert(0, 'time_s', np.arange(len(frame)) / 100.0)
            frame.insert(0, 'sample_id', s)
            frames.append(frame)
    (CACHE / 'aursad').mkdir(parents=True, exist_ok=True)
    data = pd.concat(frames, ignore_index=True)
    data.to_parquet(CACHE / 'aursad' / 'signals.parquet', index=False)
    samples = [{'sample_id': int(r.sample), 'partition': r.partition, 'label': r.label, 'rows': int((data.sample_id == r.sample).sum())} for r in picks.itertuples()]
    _write_index('aursad', {'dataset_id': 'additional_dataset_04', 'source': 'AURSAD.h5, training partition recordings (all recorded phases)',
                            'time_column': 'time_s', 'time_unit': 's from recording start (row index / 100 Hz documented rate)', 'channels': aursad.SIGNALS,
                            'units': 'Not stated in the dataset report; values are source units.', 'samples': samples})


def build_me_ad(cycles=(0, 10, 19, 25)) -> None:
    """Healthy training and validation cycles of operation 1050 (official tasks 1, 2, 5, 6 train on this family).
    Faulty cycles are test data for every official task, so none are cached."""
    from additional_datasets import me_ad
    with zipfile.ZipFile(me_ad.RAW_ZIP) as archive:
        names = me_ad.list_recordings(archive)['1050']
        frames, samples = [], []
        for index in cycles:
            partition = 'train' if index in me_ad.TRAIN_CYCLES else 'val' if index in me_ad.VAL_CYCLES else None
            _assert_permitted([partition])
            tau, dq, ddq, info = me_ad.clean_recording(me_ad.parse_csv(archive.read(names[index])))
            frame = pd.DataFrame(np.column_stack([tau, dq, ddq]), columns=[f'tau_{j}' for j in range(1, 7)] + [f'dq_{j}' for j in range(1, 7)] + [f'ddq_{j}' for j in range(1, 7)])
            frame.insert(0, 'sample_index', np.arange(len(frame), dtype=np.float64))
            frame.insert(0, 'sample_id', f'1050_cycle_{index}')
            frames.append(frame)
            samples.append({'sample_id': f'1050_cycle_{index}', 'partition': partition, 'label': 'healthy', 'rows': len(frame)})
    (CACHE / 'me_ad').mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_parquet(CACHE / 'me_ad' / 'signals.parquet', index=False)
    channels = [f'tau_{j}' for j in range(1, 7)] + [f'dq_{j}' for j in range(1, 7)] + [f'ddq_{j}' for j in range(1, 7)]
    _write_index('me_ad', {'dataset_id': 'additional_dataset_05', 'source': 'ME-AD.zip operation 1050, cleaned with me_ad.clean_recording',
                           'time_column': 'sample_index', 'time_unit': 'sample index after cleaning (about 281 Hz; removed read-error samples make time irregular)',
                           'channels': channels, 'units': 'tau in Nm (direction-corrected), dq in rad/s, ddq in rad/s2, as documented by the source.',
                           'note': 'Faulty cycles are part of every official test split and are not cached.', 'samples': samples})


BUILDERS = {'handover': build_handover, 'ur3': build_ur3, 'kuka': build_kuka, 'voraus': build_voraus, 'aursad': build_aursad, 'me_ad': build_me_ad}


def main(names=None) -> None:
    for name in names or BUILDERS:
        if name.startswith('voraus_part_'):
            build_voraus_part(int(name.rsplit('_', 1)[1]))
            continue
        print(f'Building {name} ...', flush=True)
        BUILDERS[name]()
        print(f'  done: {CACHE / name}', flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
