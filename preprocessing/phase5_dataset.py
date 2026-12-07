"""Single access point for validated UCI LP tasks used by the Phase 5 workflow."""
from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing.grouping import GroupingResult, build_overlap_groups
from preprocessing.uci_loader import load_all_uci

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / 'data' / 'raw' / 'UCI_Robot_Failures'
PROCESSED_DIR = ROOT / 'data' / 'processed' / 'uci'
TASKS = ('LP1', 'LP2', 'LP3', 'LP4', 'LP5')
NORMAL_LABEL = {'LP1': 'normal', 'LP2': 'normal', 'LP3': 'ok', 'LP4': 'normal', 'LP5': 'normal'}


@dataclass(frozen=True)
class TaskData:
    task: str
    matrices: np.ndarray
    labels: np.ndarray
    record_ids: np.ndarray
    hashes: np.ndarray
    hash_groups: np.ndarray
    overlap_groups: np.ndarray

    @property
    def classes(self) -> list[str]:
        return sorted(set(self.labels.tolist()))

    def groups(self, grouping: str = 'overlap') -> np.ndarray:
        if grouping == 'overlap':
            return self.overlap_groups
        if grouping == 'hash':
            return self.hash_groups
        raise ValueError(f"grouping must be 'overlap' or 'hash', got {grouping!r}")


@functools.lru_cache(maxsize=1)
def global_grouping() -> GroupingResult:
    """Overlap groups computed across every record in all five raw LP files."""
    raw = load_all_uci(str(RAW_DIR))
    matrices = np.concatenate([raw[t]['matrices'] for t in TASKS])
    hashes = [h for t in TASKS for h in raw[t]['hashes']]
    record_ids = [r for t in TASKS for r in raw[t]['record_ids']]
    labels = [l for t in TASKS for l in raw[t]['labels']]
    return build_overlap_groups(matrices, hashes, record_ids, labels)


@functools.lru_cache(maxsize=5)
def load_task(task: str) -> TaskData:
    """Load one LP task with quarantined conflicting records excluded."""
    task = task.upper()
    if task not in TASKS:
        raise ValueError(f'Unknown LP task {task!r}; expected one of {TASKS}.')
    folder = PROCESSED_DIR / task.lower()
    meta = pd.read_csv(folder / 'metadata.csv')
    matrices = np.load(folder / 'matrices.npy')
    lookup = global_grouping().records.set_index('record_id')['overlap_group']
    return TaskData(
        task=task,
        matrices=matrices,
        labels=meta['label'].to_numpy(dtype=str),
        record_ids=meta['record_id'].to_numpy(dtype=str),
        hashes=meta['sensor_hash'].to_numpy(dtype=str),
        hash_groups=meta['group_id'].to_numpy(dtype=str),
        overlap_groups=meta['record_id'].map(lookup).to_numpy(dtype=str),
    )
