"""Parse and validate Handover outcome label files."""
from __future__ import annotations

import collections
import json
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path

from handover import PARTITIONS

ROBOTS = ('Toyota HSR', 'Kinova Gen3')
TASKS = ('robot to human handover', 'human to robot handover')
OUTCOME_NAMES = {
    'robot to human handover': ('success', 'no approach', 'no grasp', 'drop'),
    'human to robot handover': ('success', 'no approach', 'no release', 'drop'),
}
TRIAL_PATTERN = re.compile(r'^trial\d{4}$')


class LabelError(ValueError):
    """Raised when a label record does not match the documented format."""


def global_key(partition: str, trial: str) -> str:
    """Return the globally unique key for a trial."""
    if partition not in PARTITIONS:
        raise LabelError(f'Unknown partition {partition!r}; expected one of {PARTITIONS}.')
    if not TRIAL_PATTERN.match(trial):
        raise LabelError(f'Invalid trial identifier {trial!r}; expected trialNNNN.')
    return f'{partition}/{trial}'


@dataclass(frozen=True)
class LabelRecord:
    partition: str
    trial: str
    robot: str
    task: str
    outcome: int

    @property
    def key(self) -> str:
        return global_key(self.partition, self.trial)

    @property
    def outcome_name(self) -> str:
        return OUTCOME_NAMES[self.task][self.outcome]


def parse_label(partition: str, trial: str, payload: dict) -> LabelRecord:
    """Validate one label dictionary and return a typed record."""
    if not isinstance(payload, dict):
        raise LabelError(f'{partition}/{trial}: label must be a JSON object.')
    missing = {'robot', 'task', 'outcome'} - set(payload)
    if missing:
        raise LabelError(f'{partition}/{trial}: missing label fields {sorted(missing)}.')
    robot, task, outcome = payload['robot'], payload['task'], payload['outcome']
    if robot not in ROBOTS:
        raise LabelError(f'{partition}/{trial}: unknown robot {robot!r}.')
    if task not in TASKS:
        raise LabelError(f'{partition}/{trial}: unknown task {task!r}.')
    if isinstance(outcome, bool) or not isinstance(outcome, int) or not 0 <= outcome <= 3:
        raise LabelError(f'{partition}/{trial}: outcome must be an integer from 0 to 3, got {outcome!r}.')
    global_key(partition, trial)
    return LabelRecord(partition, trial, robot, task, outcome)


def load_partition_labels(root, partition: str) -> dict[str, LabelRecord]:
    """Read one partition's label archive, rejecting duplicate trial files."""
    path = Path(root) / f'{partition}_labels.tar.gz'
    if not path.exists():
        raise FileNotFoundError(f'Label archive not found: {path}')
    records, seen = {}, collections.Counter()
    with tarfile.open(path, 'r:gz') as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith('.json'):
                continue
            trial = member.name.rsplit('/', 1)[-1][:-5]
            seen[trial] += 1
            records[trial] = parse_label(partition, trial, json.load(tar.extractfile(member)))
    duplicates = sorted(t for t, n in seen.items() if n > 1)
    if duplicates:
        raise LabelError(f'{partition}: duplicate label files for {duplicates}.')
    return records


def load_all_labels(root) -> dict[str, dict[str, LabelRecord]]:
    """Read labels for all partitions, kept in separate dictionaries."""
    return {p: load_partition_labels(root, p) for p in PARTITIONS}
