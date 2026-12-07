"""Read the Phase 8A dataset registry (the source of truth) and describe it for the dashboard.

Nothing here trains, tunes or changes a model. Only datasets with status INTEGRATED and tasks listed
under ``supported_tasks`` are offered. Research candidates are listed separately and never counted.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache

from dashboard.config import REGISTRY_PATH

UCI, HANDOVER = 'uci_robot_execution_failures', 'handover_failure_detection'

SHORT_NAMES = {UCI: 'UCI Robot Execution Failures', HANDOVER: 'Handover Failure Detection', 'additional_dataset_01': 'UR3 CobotOps',
               'additional_dataset_02': 'voraus-AD', 'additional_dataset_03': 'KUKA LWR4+ Collisions', 'additional_dataset_04': 'AURSAD',
               'additional_dataset_05': 'ME-AD'}

# Dashboard grouping requested by the Phase 8B brief. This is presentation only; it adds no capability.
GROUPS = ('Failure classification', 'Anomaly detection', 'Manipulation failure detection', 'Collision detection', 'Other validated monitoring tasks')
TASK_GROUP = {
    (UCI, 'LP1'): GROUPS[0], (UCI, 'LP2'): GROUPS[0], (UCI, 'LP3'): GROUPS[0], (UCI, 'LP4'): GROUPS[0], (UCI, 'LP5'): GROUPS[0],
    (HANDOVER, 'outcome_classification'): GROUPS[2],
    ('additional_dataset_01', 'grip_lost'): GROUPS[2], ('additional_dataset_01', 'protective_stop'): GROUPS[4], ('additional_dataset_01', 'abnormal_state'): GROUPS[1],
    ('additional_dataset_02', 'failure_diagnosis_unseen_settings'): GROUPS[0], ('additional_dataset_02', 'anomaly_detection'): GROUPS[1],
    ('additional_dataset_03', 'contact_classification'): GROUPS[3],
    ('additional_dataset_04', 'screw_failure_diagnosis'): GROUPS[0], ('additional_dataset_04', 'anomaly_detection'): GROUPS[1],
    ('additional_dataset_05', 'official_task_1'): GROUPS[1], ('additional_dataset_05', 'official_task_3'): GROUPS[1], ('additional_dataset_05', 'official_task_7'): GROUPS[1],
}

TASK_TITLES = {
    'LP1': 'LP1 - failures in approach to grasp position', 'LP2': 'LP2 - failures in transfer of a part', 'LP3': 'LP3 - position of part after a transfer failure',
    'LP4': 'LP4 - failures in approach to ungrasp position', 'LP5': 'LP5 - failures in motion with part',
    'outcome_classification': 'Handover outcome classification (success, no approach, no grasp/release, drop)',
    'grip_lost': 'Grip-loss event detection', 'protective_stop': 'Protective-stop event detection', 'abnormal_state': 'Abnormal state detection (unsupervised)',
    'failure_diagnosis_unseen_settings': 'Failure diagnosis on unseen recording settings', 'anomaly_detection': 'Anomaly detection (unsupervised)',
    'contact_classification': 'Contact classification (free motion, intentional contact, accidental collision)',
    'screw_failure_diagnosis': 'Screwdriving failure diagnosis',
    'official_task_1': 'Official task 1 - joint 3 lubricant-loss detection (operation family 105)',
    'official_task_3': 'Official task 3 - joint 3 lubricant-loss detection (operation family 3)',
    'official_task_7': 'Official task 7 - joint 3 lubricant-loss detection (families 3 and 2)',
}

# The label that means "no failure" in each classification task. Used only to label a prediction NORMAL or ABNORMAL.
NORMAL_CLASS = {(UCI, 'LP1'): 'normal', (UCI, 'LP2'): 'normal', (UCI, 'LP3'): 'ok', (UCI, 'LP4'): 'normal', (UCI, 'LP5'): 'normal',
                (HANDOVER, 'outcome_classification'): 'success', ('additional_dataset_01', 'grip_lost'): '0', ('additional_dataset_01', 'protective_stop'): '0',
                ('additional_dataset_02', 'failure_diagnosis_unseen_settings'): 'normal_operation', ('additional_dataset_03', 'contact_classification'): 'free_motion',
                ('additional_dataset_04', 'screw_failure_diagnosis'): 'normal'}

CLASS_DISPLAY = {('additional_dataset_01', 'grip_lost'): {'0': 'no grip loss', '1': 'grip lost'},
                 ('additional_dataset_01', 'protective_stop'): {'0': 'no protective stop', '1': 'protective stop'}}

# Phase 5 anomaly detectors are stored inside the UCI bundles. Phase 5 validated them for these tasks only
# (LP3 shares its sensor records and normal subset with LP2, see anomaly_detection/validated_anomaly.py).
UCI_VALIDATED_ANOMALY_TASKS = ('LP1', 'LP2', 'LP4', 'LP5')

INPUT_KINDS = {
    UCI: 'One post-failure window: 15 time steps x 6 channels (Fx, Fy, Fz, Tx, Ty, Tz), uncalibrated counts.',
    HANDOVER: 'One completed handover recording: timestamp_s plus six wrench channels (Fx, Fy, Fz, Tx, Ty, Tz), at least 0.5 s long.',
    'additional_dataset_01': 'Either engineered feature rows (39 named features) or raw UR3 rows with the 13 signal columns (features are computed with additional_datasets.ur3_cobotops).',
    'additional_dataset_02': 'Engineered per-sample feature rows (650 named features: mean, std, min, max and RMS of 130 controller signals).',
    'additional_dataset_03': 'Either engineered feature rows (56 named features) or one raw window of 1024 rows x 7 joint-torque columns in Nm (features are computed with additional_datasets.kuka_collisions).',
    'additional_dataset_04': 'Engineered per-recording feature rows (105 named features: mean, std, min, max and RMS of 21 signals).',
    'additional_dataset_05': 'Engineered per-cycle feature rows (48 named features from joint torque, velocity and acceleration).',
}


@dataclass
class TaskInfo:
    dataset_id: str
    task: str
    task_type: str
    group: str
    title: str
    interface: str
    model_path: str
    model_sha256: str | None
    model_id: str | None
    algorithm: str | None
    validation_method: str
    metrics: dict
    classes: list = field(default_factory=list)
    feature_count: int | None = None


@dataclass
class DatasetInfo:
    dataset_id: str
    name: str
    full_name: str
    status: str
    robot_platform: str
    platforms: list
    sensor_modalities: list
    sensor_format: str
    usable_observations: int | None
    failure_categories: list
    preprocessing_module: str
    feature_schema: str
    evaluation_report: str
    source: str
    citation: str
    license: str
    integrity_status: str | None
    limitations: list
    not_supported: dict
    input_kind: str
    tasks: list


def _platforms(value: str) -> list[str]:
    return [p.strip() for p in value.split(',')] if ',' in value else [value]


def _categories(entry: dict) -> list[str]:
    value = entry.get('failure_categories')
    if isinstance(value, list):
        return [str(v) for v in value]
    return [str(value)] if value else []


@lru_cache(maxsize=4)
def _raw(path: str = str(REGISTRY_PATH)) -> dict:
    return json.loads(open(path, encoding='utf-8').read())


def load(path=REGISTRY_PATH) -> dict:
    """Return the registry dictionary. Raises FileNotFoundError or ValueError when it is unusable."""
    data = _raw(str(path))
    if 'datasets' not in data:
        raise ValueError('The dataset registry has no "datasets" section.')
    return data


def datasets(path=REGISTRY_PATH) -> list[DatasetInfo]:
    """Integrated datasets only, in registry order."""
    out = []
    for dataset_id, entry in load(path)['datasets'].items():
        if entry.get('status') != 'INTEGRATED':
            continue
        tasks = []
        for task, spec in (entry.get('supported_tasks') or {}).items():
            tasks.append(TaskInfo(dataset_id=dataset_id, task=task, task_type=spec['task_type'], group=TASK_GROUP.get((dataset_id, task), GROUPS[4]),
                                  title=TASK_TITLES.get(task, task), interface=spec.get('interface', ''), model_path=spec.get('model_path', ''),
                                  model_sha256=spec.get('model_sha256'), model_id=spec.get('model_id'), algorithm=spec.get('algorithm'),
                                  validation_method=spec.get('validation_method', ''), metrics=spec.get('metrics', {}), classes=[str(c) for c in spec.get('classes', [])],
                                  feature_count=spec.get('feature_count')))
        out.append(DatasetInfo(dataset_id=dataset_id, name=SHORT_NAMES.get(dataset_id, entry.get('dataset_name', dataset_id)), full_name=entry.get('dataset_name', dataset_id),
                               status=entry['status'], robot_platform=entry.get('robot_platform', ''), platforms=_platforms(entry.get('robot_platform', '')),
                               sensor_modalities=list(entry.get('sensor_modalities', [])), sensor_format=entry.get('sensor_format', ''),
                               usable_observations=entry.get('usable_observations'), failure_categories=_categories(entry),
                               preprocessing_module=entry.get('preprocessing_module', ''), feature_schema=entry.get('feature_schema', ''),
                               evaluation_report=entry.get('evaluation_report', ''), source=entry.get('source', ''), citation=entry.get('research_citation', ''),
                               license=entry.get('license', ''), integrity_status=entry.get('integrity_status'), limitations=list(entry.get('limitations', [])),
                               not_supported=dict(entry.get('not_supported', {})), input_kind=INPUT_KINDS.get(dataset_id, ''), tasks=tasks))
    return out


def dataset(dataset_id: str) -> DatasetInfo:
    for item in datasets():
        if item.dataset_id == dataset_id:
            return item
    raise KeyError(f'Dataset {dataset_id!r} is not an integrated dataset in the registry.')


def task(dataset_id: str, task_name: str) -> TaskInfo:
    for item in dataset(dataset_id).tasks:
        if item.task == task_name:
            return item
    raise KeyError(f'Task {task_name!r} is not registered for {dataset_id}.')


def all_tasks() -> list[TaskInfo]:
    return [t for d in datasets() for t in d.tasks]


def candidates() -> list[dict]:
    """Researched datasets that are not integrated (shown for transparency, never counted)."""
    raw = load().get('candidates', {})
    items = raw.values() if isinstance(raw, dict) else raw
    integrated = {d.full_name for d in datasets()}
    return [c for c in items if isinstance(c, dict) and c.get('dataset_name') not in integrated]


def named_platforms() -> list[str]:
    names = []
    for item in datasets():
        for p in item.platforms:
            if p and p.lower() != 'not named in documentation' and p not in names:
                names.append(p)
    return names


def summary() -> dict:
    items, tasks = datasets(), all_tasks()
    classifiers = [t for t in tasks if t.task_type == 'classification']
    detectors = [t for t in tasks if t.task_type == 'anomaly_detection']
    return {'datasets': len(items), 'named_platforms': len(named_platforms()), 'unnamed_platform_datasets': sum(1 for d in items if 'not named' in d.robot_platform.lower()),
            'classification_models': len(classifiers), 'registry_detectors': len(detectors), 'uci_detectors': len(UCI_VALIDATED_ANOMALY_TASKS),
            'tasks': len(tasks), 'severity_modules': 1}


def display_class(dataset_id: str, task_name: str, value) -> str:
    if value is None:
        return '-'
    return CLASS_DISPLAY.get((dataset_id, task_name), {}).get(str(value), str(value))
