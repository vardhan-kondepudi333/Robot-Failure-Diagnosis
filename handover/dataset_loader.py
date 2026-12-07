"""Partition-safe access to Handover labels and sensor recordings."""
from __future__ import annotations

import io
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from handover import PARTITIONS, TRAINING_ARCHIVE_NAME
from handover.archive_validator import STATUS_COMPLETE, STATUS_USABLE, assess_training_archive
from handover.label_parser import LabelRecord, global_key, load_all_labels

SENSOR_ARCHIVES = {'training': 'sample_training_set.tar.gz', 'val': 'val_set.tar.gz', 'test': 'test_set.tar.gz'}
BLOCKED_MESSAGE = 'BLOCKED — TRAINING SENSOR DATA MISSING'


def sensor_archive_name(root, partition: str) -> str:
    """Return the partition's sensor archive, preferring the full training archive when it exists."""
    if partition == 'training' and (Path(root) / TRAINING_ARCHIVE_NAME).exists():
        return TRAINING_ARCHIVE_NAME
    return SENSOR_ARCHIVES[partition]


class PartitionAccessError(PermissionError):
    """Raised when code asks for held-out sensor data without declaring why."""


class TrainingDataMissingError(RuntimeError):
    """Raised when training is requested without the complete training archive."""


@dataclass(frozen=True)
class TrialMatch:
    key: str
    partition: str
    trial: str
    has_label: bool
    has_sensors: bool


def match_labels_to_sensors(partition: str, labels, sensor_trials) -> list[TrialMatch]:
    """Match one partition's labels and sensor trials by trial identifier."""
    labelled, sensed = set(labels), set(sensor_trials)
    return [TrialMatch(global_key(partition, t), partition, t, t in labelled, t in sensed) for t in sorted(labelled | sensed)]


def assert_partitions_disjoint(keys_by_partition: dict[str, list[str]]) -> None:
    """Fail if any global key appears in more than one partition or under the wrong partition."""
    seen = {}
    for partition, keys in keys_by_partition.items():
        for key in keys:
            if not key.startswith(f'{partition}/'):
                raise ValueError(f'Key {key!r} does not belong to partition {partition!r}.')
            if key in seen:
                raise ValueError(f'Key {key!r} appears in both {seen[key]!r} and {partition!r}.')
            seen[key] = partition


def require_training_data(root) -> dict:
    """Return the archive assessment, or raise if supervised training must not start."""
    labels = load_all_labels(root)['training']
    assessment = assess_training_archive(root, labels)
    if assessment['status'] not in (STATUS_COMPLETE, STATUS_USABLE):
        raise TrainingDataMissingError(f'{BLOCKED_MESSAGE}: {assessment["message"]}')
    return assessment


class HandoverDataset:
    """Read-only view of the dataset. There is deliberately no method that merges partitions."""

    def __init__(self, root):
        self.root = Path(root)
        self.labels: dict[str, dict[str, LabelRecord]] = load_all_labels(self.root)

    def partition_labels(self, partition: str) -> dict[str, LabelRecord]:
        if partition not in PARTITIONS:
            raise ValueError(f'Unknown partition {partition!r}; expected one of {PARTITIONS}.')
        return self.labels[partition]

    def training_archive_available(self) -> bool:
        return (self.root / TRAINING_ARCHIVE_NAME).exists()

    def load_training_sample(self, trial: str) -> dict:
        """Load wrench data for a trial from the two-trial sample training archive."""
        return self._load_wrench('training', trial)

    def load_held_out_trial(self, partition: str, trial: str, purpose: str | None = None) -> dict:
        """Load held-out wrench data. Only integrity checks and frozen-model evaluation are permitted."""
        if partition not in ('val', 'test'):
            raise ValueError('Held-out access applies only to the val and test partitions.')
        if purpose not in ('integrity_check', 'frozen_model_evaluation'):
            raise PartitionAccessError(f'Access to {partition} sensor data needs a permitted purpose, got {purpose!r}.')
        return self._load_wrench(partition, trial)

    def _load_wrench(self, partition: str, trial: str) -> dict:
        wanted = {'wrench.npy': 'wrench', 'wrench_ts.npy': 'timestamps', 'task_info.json': 'task_info'}
        out = {}
        with tarfile.open(self.root / SENSOR_ARCHIVES[partition], 'r|gz') as tar:
            for member in tar:
                parts = member.name.split('/')
                if member.isfile() and trial in parts and parts[-1] in wanted and parts[-2] == trial:
                    data = tar.extractfile(member).read()
                    out[wanted[parts[-1]]] = json.loads(data) if parts[-1].endswith('.json') else np.load(io.BytesIO(data), allow_pickle=False)
                    if len(out) == len(wanted):
                        break
        if len(out) != len(wanted):
            raise FileNotFoundError(f'{global_key(partition, trial)} has no complete sensor recording in {SENSOR_ARCHIVES[partition]}.')
        return {**out, 'key': global_key(partition, trial)}
