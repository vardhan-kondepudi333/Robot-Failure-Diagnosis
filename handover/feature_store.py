"""Extract wrench features partition by partition, with explicit access rules for held-out data.

Validation features may be read only for model selection. Test features may be read only after
the frozen manifest exists. Flat recordings are excluded by a rule that never looks at labels.
"""
from __future__ import annotations

import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from handover.archive_validator import _trial_of
from handover.dataset_loader import PartitionAccessError, sensor_archive_name
from handover.feature_extraction import HandoverInputError, extract_features, feature_names
from handover.label_parser import global_key, load_partition_labels
from handover.sensor_parser import is_flat_recording

PERMITTED_PURPOSES = {'training': 'model_training', 'val': 'model_selection', 'test': 'frozen_model_evaluation'}
META_COLUMNS = ['key', 'partition', 'trial', 'robot', 'task', 'outcome', 'duration_s']
FROZEN_MANIFEST = Path('models') / 'saved' / 'phase7' / 'frozen_manifest.json'


def iter_wrench_recordings(path):
    """Stream (trial, wrench, timestamps) from a sensor archive without extracting it to disk."""
    pending: dict[str, dict] = {}
    with tarfile.open(path, 'r|gz') as tar:
        for member in tar:
            if not member.isfile():
                continue
            trial, stream, rest = _trial_of(member.name)
            if trial is None or stream not in ('wrench.npy', 'wrench_ts.npy') or len(rest) != 1:
                continue
            array = np.load(io.BytesIO(tar.extractfile(member).read()), allow_pickle=False)
            slot = pending.setdefault(trial, {})
            slot[stream] = array
            if len(slot) == 2:
                yield trial, slot['wrench.npy'], slot['wrench_ts.npy']
                del pending[trial]
    if pending:
        raise ValueError(f'Incomplete wrench recordings in {Path(path).name}: {sorted(pending)}')


def check_access(root, partition: str, purpose: str | None) -> None:
    """Refuse feature access that is not allowed for this partition."""
    if PERMITTED_PURPOSES.get(partition) != purpose:
        raise PartitionAccessError(f'{partition} features may only be used for {PERMITTED_PURPOSES.get(partition)!r}, got {purpose!r}.')
    if partition == 'test' and not (Path(root) / FROZEN_MANIFEST).exists():
        raise PartitionAccessError('Test features are locked until the models are frozen.')


def extract_partition(root, partition: str, purpose: str | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (usable feature rows, excluded recordings) for one partition."""
    check_access(root, partition, purpose)
    labels = load_partition_labels(root, partition)
    names = feature_names()
    rows, excluded = [], []
    for trial, wrench, timestamps in iter_wrench_recordings(Path(root) / sensor_archive_name(root, partition)):
        if trial not in labels:
            raise ValueError(f'{partition}/{trial} has sensor data but no label.')
        label = labels[trial]
        meta = {'key': global_key(partition, trial), 'partition': partition, 'trial': trial, 'robot': label.robot, 'task': label.task}
        if is_flat_recording(wrench):
            excluded.append({**meta, 'outcome': label.outcome, 'reason': 'flat wrench recording'})
            continue
        try:
            values = extract_features(wrench, timestamps)
        except HandoverInputError as exc:
            excluded.append({**meta, 'outcome': label.outcome, 'reason': str(exc)})
            continue
        duration = float(timestamps[-1] - timestamps[0])
        rows.append({**meta, 'outcome': label.outcome, 'duration_s': duration, **dict(zip(names, values))})
    missing = sorted(set(labels) - {r['trial'] for r in rows} - {r['trial'] for r in excluded})
    if missing:
        raise ValueError(f'{partition}: labelled trials without sensors: {missing}')
    frame = pd.DataFrame(rows, columns=META_COLUMNS + names).sort_values('key').reset_index(drop=True)
    return frame, pd.DataFrame(excluded, columns=META_COLUMNS[:6] + ['reason'])
