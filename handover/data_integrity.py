"""Run the full Handover integrity audit and save pass/fail results.

Validation and test sensor values are checked only for format and corruption. No feature,
statistic or model output is computed from them.

Run:  python -m handover.data_integrity
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from handover import PARTITIONS
from handover.archive_validator import assess_training_archive, scan_sensor_archive
from handover.dataset_loader import HandoverDataset, assert_partitions_disjoint, match_labels_to_sensors, sensor_archive_name
from handover.feature_extraction import extract_features, feature_names, resample_uniform

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / 'reports' / 'phase6_artifacts'

# Datasheet Table I, reported by robot, task and outcome code.
DATASHEET_TABLE_I = {
    ('Toyota HSR', 'robot to human handover'): (68, 50, 49, 58),
    ('Toyota HSR', 'human to robot handover'): (51, 46, 57, 66),
    ('Kinova Gen3', 'robot to human handover'): (18, 17, 17, 20),
    ('Kinova Gen3', 'human to robot handover'): (19, 18, 17, 18),
}


def find_duplicate_recordings(trial_rows: pd.DataFrame) -> pd.DataFrame:
    """List wrench recordings with identical content."""
    present = trial_rows.dropna(subset=['wrench_sha256'])
    repeated = present[present.duplicated('wrench_sha256', keep=False)]
    return repeated[['key', 'partition', 'trial', 'wrench_sha256']].sort_values(['wrench_sha256', 'key'])


def table_one_comparison(dataset: HandoverDataset) -> pd.DataFrame:
    counts = collections.Counter((r.robot, r.task, r.outcome) for p in PARTITIONS for r in dataset.labels[p].values())
    rows = []
    for (robot, task), expected in DATASHEET_TABLE_I.items():
        for outcome, value in enumerate(expected):
            rows.append({'robot': robot, 'task': task, 'outcome': outcome, 'datasheet_trials': value,
                         'label_files': counts[(robot, task, outcome)], 'match': value == counts[(robot, task, outcome)]})
    return pd.DataFrame(rows)


def verify_sample_features(dataset: HandoverDataset) -> pd.DataFrame:
    """Compare production features with an independent loop-based calculation on sample trials."""
    rows = []
    for trial in sorted(dataset.labels['training']):
        if trial not in ('trial0000', 'trial0002'):
            continue
        rec = dataset.load_training_sample(trial)
        produced = extract_features(rec['wrench'], rec['timestamps'])
        u = resample_uniform(rec['wrench'].astype(float), rec['timestamps'].astype(float))
        for c, name in enumerate(('Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz')):
            x = u[:, c].tolist(); n = len(x); mean = sum(x) / n
            checks = {'mean': mean, 'rms': (sum(v * v for v in x) / n) ** .5, 'range': max(x) - min(x),
                      'integrated_square': sum((a * a + b * b) * .005 for a, b in zip(x, x[1:])),
                      'total_variation_rate': sum(abs(b - a) for a, b in zip(x, x[1:])) / ((n - 1) * .01)}
            names = feature_names()
            for stat, value in checks.items():
                got = produced[names.index(f'{name}_{stat}')]
                rows.append({'trial': trial, 'feature': f'{name}_{stat}', 'production': got, 'independent': value, 'match': bool(np.isclose(got, value, rtol=1e-9, atol=1e-9))})
    return pd.DataFrame(rows)


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    dataset = HandoverDataset(ROOT)
    scans = dict(zip(PARTITIONS, Parallel(n_jobs=3)(delayed(scan_sensor_archive)(ROOT / sensor_archive_name(ROOT, p), p) for p in PARTITIONS)))
    trial_rows, summary = [], []
    for partition in PARTITIONS:
        scan, labels = scans[partition], dataset.labels[partition]
        matches = match_labels_to_sensors(partition, labels, scan.trials)
        for match in matches:
            s = scan.trials.get(match.trial); label = labels.get(match.trial)
            errors = list(s.errors) if s else []
            if s and label and s.task_info and (s.task_info.get('robot') != label.robot or s.task_info.get('task') != label.task):
                errors.append('task_info.json disagrees with the label file.')
            if s and not label:
                errors.append('sensor recording has no label.')
            trial_rows.append({'key': match.key, 'partition': partition, 'trial': match.trial, 'has_label': match.has_label, 'has_sensors': match.has_sensors,
                               'robot': label.robot if label else None, 'task': label.task if label else None,
                               'wrench_samples': s.shapes.get('wrench.npy', (None,))[0] if s else None, 'video_frames': s.shapes.get('head_cam_ts.npy', (None,))[0] if s else None,
                               'wrench_sha256': s.wrench_sha256 if s else None, 'valid_sensor_record': bool(s and match.has_label and not errors),
                               'errors': ' ; '.join(errors), 'warnings': ' ; '.join(s.warnings) if s else ''})
    trials = pd.DataFrame(trial_rows)
    assert_partitions_disjoint({p: trials[trials.partition == p].key.tolist() for p in PARTITIONS})
    for partition in PARTITIONS:
        part = trials[trials.partition == partition]
        summary.append({'partition': partition, 'sensor_archive': sensor_archive_name(ROOT, partition), 'archive_read_status': scans[partition].status,
                        'label_records': int(part.has_label.sum()), 'sensor_recordings': int(part.has_sensors.sum()), 'valid_sensor_records': int(part.valid_sensor_record.sum()),
                        'labels_without_sensors': int((part.has_label & ~part.has_sensors).sum()), 'sensors_without_labels': int((part.has_sensors & ~part.has_label).sum()),
                        'records_with_errors': int((part.errors != '').sum()), 'records_with_warnings': int((part.warnings != '').sum())})
    trials.to_csv(ARTIFACTS / 'handover_trial_integrity.csv', index=False)
    pd.DataFrame(summary).to_csv(ARTIFACTS / 'handover_integrity_summary.csv', index=False)
    find_duplicate_recordings(trials).to_csv(ARTIFACTS / 'handover_duplicate_recordings.csv', index=False)
    table_one_comparison(dataset).to_csv(ARTIFACTS / 'handover_datasheet_table_check.csv', index=False)
    verify_sample_features(dataset).to_csv(ARTIFACTS / 'handover_feature_verification.csv', index=False)
    warning_types = collections.Counter()
    for row in trials.itertuples():
        for w in filter(None, str(row.warnings).split(' ; ')):
            warning_types[(row.partition, w.split(':')[0])] += 1
    pd.DataFrame([{'partition': p, 'warning': w, 'trials': n} for (p, w), n in sorted(warning_types.items())], columns=['partition', 'warning', 'trials']).to_csv(ARTIFACTS / 'handover_warning_types.csv', index=False)
    assessment = assess_training_archive(ROOT, dataset.labels['training'])
    (ARTIFACTS / 'handover_training_archive_status.json').write_text(json.dumps({k: v for k, v in assessment.items() if k != 'missing_trials'} | {'missing_trial_count': len(assessment['missing_trials'])}, indent=2))
    print(pd.DataFrame(summary).to_string())


if __name__ == '__main__':
    main()
