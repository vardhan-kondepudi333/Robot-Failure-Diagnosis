"""Read-only audit of the Handover Failure Detection archives.

Validation and test archives are only listed. Their sensor arrays are never read, and
nothing is extracted to disk. Sensor values are read only for the two sample training
trials, in memory, to check format and label agreement.

Run:  python -m preprocessing.handover_audit
"""
from __future__ import annotations

import collections
import io
import json
import tarfile

import numpy as np
import pandas as pd

from preprocessing.phase5_dataset import ROOT

ARTIFACTS = ROOT / 'reports' / 'phase5_artifacts'
SPLITS = {'training': 'sample_training_set.tar.gz', 'val': 'val_set.tar.gz', 'test': 'test_set.tar.gz'}
REQUIRED_STREAMS = {'wrench.npy', 'wrench_resampled.npy', 'wrench_ts.npy', 'joint_positions.npy', 'joint_velocities.npy',
                    'joint_efforts.npy', 'robot_actions.npy', 'human_activity.npy', 'task_info.json', 'head_cam.mp4'}


def load_labels(split: str) -> dict:
    labels = {}
    with tarfile.open(ROOT / f'{split}_labels.tar.gz', 'r:gz') as tar:
        for member in tar:
            if member.isfile() and member.name.endswith('.json'):
                labels[member.name.rsplit('/', 1)[-1][:-5]] = json.load(tar.extractfile(member))
    return labels


def list_sensor_trials(archive: str) -> dict[str, set]:
    trials = collections.defaultdict(set)
    with tarfile.open(ROOT / archive, 'r:gz') as tar:
        for member in tar:
            parts = member.name.strip('./').split('/')
            trial = next((p for p in parts if p.startswith('trial')), None)
            if trial and member.isfile() and len(parts) > parts.index(trial) + 1:
                trials[trial].add(parts[parts.index(trial) + 1])
    return trials


def inspect_sample_trials(labels: dict) -> pd.DataFrame:
    rows = []
    with tarfile.open(ROOT / SPLITS['training'], 'r:gz') as tar:
        members = {m.name: m for m in tar if m.isfile() and m.name.rsplit('/', 1)[-1] in ('wrench.npy', 'task_info.json')}
        for name, member in sorted(members.items()):
            if not name.endswith('wrench.npy'):
                continue
            trial = name.split('/')[-2]
            wrench = np.load(io.BytesIO(tar.extractfile(member).read()), allow_pickle=False)
            info = json.load(tar.extractfile(members[name.replace('wrench.npy', 'task_info.json')]))
            label = labels[trial]
            rows.append({'trial': trial, 'wrench_shape': str(wrench.shape), 'wrench_non_finite_values': int((~np.isfinite(wrench)).sum()),
                         'label_robot': label['robot'], 'label_task': label['task'], 'label_outcome': label['outcome'],
                         'task_info': json.dumps(info, sort_keys=True)})
    return pd.DataFrame(rows)


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    labels = {s: load_labels(s) for s in SPLITS}
    sensors = {s: list_sensor_trials(a) for s, a in SPLITS.items()}
    rows, distribution = [], []
    for split in SPLITS:
        lab, sen = set(labels[split]), set(sensors[split])
        missing_streams = sum(1 for streams in sensors[split].values() if not REQUIRED_STREAMS <= streams)
        rows.append({'split': split, 'sensor_archive': SPLITS[split], 'label_files': len(lab), 'trials_with_sensor_files': len(sen),
                     'labels_with_sensor_files': len(lab & sen), 'labels_missing_sensor_files': len(lab - sen),
                     'sensor_trials_missing_labels': len(sen - lab), 'trials_missing_required_streams': missing_streams})
        frame = pd.DataFrame(labels[split].values())
        for key, count in frame.groupby(['robot', 'task', 'outcome']).size().items():
            distribution.append({'split': split, 'robot': key[0], 'task': key[1], 'outcome': key[2], 'trials': int(count),
                                 'trials_with_sensor_files': sum(1 for t, v in labels[split].items() if t in sensors[split]
                                                                 and (v['robot'], v['task'], v['outcome']) == key)})
    pd.DataFrame(rows).to_csv(ARTIFACTS / 'handover_split_inventory.csv', index=False)
    pd.DataFrame(distribution).to_csv(ARTIFACTS / 'handover_label_distribution.csv', index=False)
    inspect_sample_trials(labels['training']).to_csv(ARTIFACTS / 'handover_sample_trial_checks.csv', index=False)
    pd.DataFrame({'trial_missing_sensor_files': sorted(set(labels['training']) - set(sensors['training']))}).to_csv(ARTIFACTS / 'handover_missing_training_trials.csv', index=False)
    overlap = []
    for a, b in (('training', 'val'), ('training', 'test'), ('val', 'test')):
        common = set(labels[a]) & set(labels[b])
        differ = sum(1 for t in common if labels[a][t] != labels[b][t])
        overlap.append({'split_a': a, 'split_b': b, 'shared_trial_ids': len(common), 'shared_ids_with_different_metadata': differ})
    pd.DataFrame(overlap).to_csv(ARTIFACTS / 'handover_trial_id_reuse.csv', index=False)
    print(pd.DataFrame(rows).to_string()); print(pd.DataFrame(overlap).to_string())


if __name__ == '__main__':
    main()
