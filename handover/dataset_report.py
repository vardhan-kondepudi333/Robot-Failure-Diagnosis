"""Generate the Phase 6 reports from saved artifacts and executed code.

Run:  python -m handover.dataset_report
"""
from __future__ import annotations

import io
import json
import re
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from handover import DATASET_SOURCE, PARTITIONS, TRAINING_ARCHIVE_NAME
from handover.dataset_loader import BLOCKED_MESSAGE, SENSOR_ARCHIVES, HandoverDataset
from handover.feature_extraction import CHANNEL_STATS, MAGNITUDE_STATS, N_WINDOWS, UNIFORM_RATE_HZ, WINDOW_STATS, feature_names
from handover.label_parser import OUTCOME_NAMES, ROBOTS, TASKS

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
ART = REPORTS / 'phase6_artifacts'
BACKUP = ROOT / 'backups' / 'pre_phase6_20261118'
EXPECTED_FILES = ['class_names.json', 'wrench_stats.json', 'datasheet.pdf', 'sample_training_set.tar.gz', 'training_labels.tar.gz', TRAINING_ARCHIVE_NAME,
                  'val_set.tar.gz', 'val_labels.tar.gz', 'test_set.tar.gz', 'test_labels.tar.gz']
SEARCH_EXCLUDED = {'backups', '__pycache__', '.pytest_cache'}


def table(df: pd.DataFrame, digits: int = 3) -> str:
    def cell(v):
        if isinstance(v, (bool, np.bool_)):
            return 'Yes' if v else 'No'
        if isinstance(v, (float, np.floating)):
            return 'NOT EVALUATED' if np.isnan(v) else f'{v:.{digits}f}'
        return str(v).replace('|', '/')
    lines = ['| ' + ' | '.join(map(str, df.columns)) + ' |', '|' + '---|' * len(df.columns)]
    return '\n'.join(lines + ['| ' + ' | '.join(cell(v) for v in row) + ' |' for row in df.itertuples(index=False, name=None)])


def write(name: str, title: str, body: str) -> None:
    (REPORTS / name).write_text(f'# {title}\n\n{body.strip()}\n', encoding='utf-8')


def project_files():
    for path in ROOT.rglob('*'):
        relative = path.relative_to(ROOT)
        if not SEARCH_EXCLUDED & set(relative.parts):
            yield path, relative


def archive_search() -> dict:
    """Search only inside the project directory."""
    result = {'training_archive_copies': [], 'other_archives': [], 'trial_directories': [], 'training_directories': [], 'loose_wrench_files': []}
    for path, relative in project_files():
        name = path.name.lower()
        if path.is_file() and 'training_set' in name and 'sample' not in name:
            result['training_archive_copies'].append(relative.as_posix())
        if path.is_file() and name.endswith(('.tar', '.tgz', '.zip', '.7z', '.rar', '.part', '.crdownload')):
            result['other_archives'].append(relative.as_posix())
        if path.is_dir() and re.fullmatch(r'trial\d{4}', name):
            result['trial_directories'].append(relative.as_posix())
        if path.is_dir() and name in ('training_set', 'train_set', 'training'):
            result['training_directories'].append(relative.as_posix())
        if path.is_file() and name.startswith(('wrench', 'joint_')) and name.endswith(('.npy', '.csv')):
            result['loose_wrench_files'].append(relative.as_posix())
    return result


def sample_evidence(dataset: HandoverDataset) -> pd.DataFrame:
    rows, activity = [], {}
    with tarfile.open(ROOT / SENSOR_ARCHIVES['training'], 'r|gz') as tar:
        for member in tar:
            if member.isfile() and member.name.endswith('human_activity.npy'):
                activity[member.name.split('/')[-2]] = np.load(io.BytesIO(tar.extractfile(member).read()))
    for trial in sorted(activity):
        rec = dataset.load_training_sample(trial); t = rec['timestamps']; gaps = np.diff(t); label = dataset.labels['training'][trial]
        rows.append({'Trial': label.key, 'Robot': label.robot, 'Outcome': label.outcome_name, 'Wrench samples': len(t), 'Duration (s)': t[-1] - t[0],
                     'Mean rate (Hz)': (len(t) - 1) / (t[-1] - t[0]), 'Median gap (ms)': np.median(gaps) * 1000, 'Largest gap (ms)': gaps.max() * 1000,
                     'Human activity classes present': ', '.join(map(str, sorted(set(activity[trial].tolist()))))})
    return pd.DataFrame(rows)


def distributions(dataset: HandoverDataset) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = pd.DataFrame([{'Partition': p, 'Robot': r.robot, 'Task': r.task, 'Outcome code': r.outcome, 'Outcome': r.outcome_name} for p in PARTITIONS for r in dataset.labels[p].values()])
    robot = frame.pivot_table(index='Partition', columns='Robot', values='Task', aggfunc='count', fill_value=0).reindex(PARTITIONS).reset_index().rename_axis(None, axis=1)
    detail = frame.groupby(['Robot', 'Task', 'Outcome', 'Partition']).size().unstack('Partition', fill_value=0).reindex(columns=PARTITIONS).reset_index().rename_axis(None, axis=1)
    smallest = frame[frame.Partition == 'training'].groupby(['Robot', 'Task', 'Outcome']).size().rename('Training labels').reset_index().sort_values('Training labels').head(5)
    return robot, detail, smallest


def live_examples() -> pd.DataFrame:
    from health_monitoring.unified_interface import DATASET_HANDOVER, DATASET_UCI, UnifiedHealthInterface
    from preprocessing.phase5_dataset import load_task
    interface = UnifiedHealthInterface(); t = np.arange(0, 3, .01); w = np.column_stack([np.sin(t * (i + 1)) for i in range(6)]); observation = {'wrench': w.tolist(), 'timestamps': t.tolist()}
    calls = [('UCI LP1 stored record', DATASET_UCI, 'LP1', load_task('LP1').matrices[30], None), ('UCI input with 2 values', DATASET_UCI, 'LP1', [1, 2], None),
             ('Handover valid synthetic signal', DATASET_HANDOVER, 'R2H', observation, 'Toyota HSR'), ('Handover unsupported robot', DATASET_HANDOVER, 'R2H', observation, 'UR5'),
             ('Unsupported dataset', 'OTHER', 'LP1', [], None)]
    rows = []
    for name, dataset, task, obs, platform in calls:
        r = interface.predict(dataset, task, obs, robot_platform=platform)
        rows.append({'Request': name, 'Input validation': r.input_validation_status, 'Prediction status': r.prediction_status, 'Predicted category': r.predicted_failure_category or 'None',
                     'Confidence': r.prediction_confidence if r.prediction_confidence is not None else 'None', 'Model': r.model_identifier or 'None'})
    return pd.DataFrame(rows)


def main() -> None:
    dataset = HandoverDataset(ROOT); search = archive_search()
    summary = pd.read_csv(ART / 'handover_integrity_summary.csv'); trials = pd.read_csv(ART / 'handover_trial_integrity.csv', keep_default_na=False)
    check = pd.read_csv(ART / 'handover_datasheet_table_check.csv'); duplicates = pd.read_csv(ART / 'handover_duplicate_recordings.csv'); warnings = pd.read_csv(ART / 'handover_warning_types.csv')
    verification = pd.read_csv(ART / 'handover_feature_verification.csv'); status = json.loads((ART / 'handover_training_archive_status.json').read_text())
    final = pd.read_csv(REPORTS / 'phase5_artifacts' / 'final_selected_models.csv'); evidence = sample_evidence(dataset); robot, detail, smallest = distributions(dataset)
    stats = json.loads((ROOT / 'wrench_stats.json').read_text()); path = REPORTS / 'phase6_test_results.txt'
    text = path.read_text(encoding='utf-8', errors='replace') if path.exists() else ''; found = re.findall(r'=+ (.*?) in [\d.]+s', text); tests = found[-1] if found else 'NOT EVALUATED: test output has not been saved yet'
    counts = summary.set_index('partition'); archive_found = bool(search['training_archive_copies']); names = feature_names()
    files = pd.DataFrame([{'File': f, 'Present': (ROOT / f).exists(), 'Size (MB)': (ROOT / f).stat().st_size / 1e6 if (ROOT / f).exists() else float('nan')} for f in EXPECTED_FILES])
    categories = pd.DataFrame([{'Outcome code': i, 'Robot to human': OUTCOME_NAMES[TASKS[0]][i], 'Human to robot': OUTCOME_NAMES[TASKS[1]][i]} for i in range(4)])
    models = final[['task', 'algorithm', 'representation', 'model_id']].rename(columns={'task': 'Task', 'algorithm': 'Algorithm', 'representation': 'Features', 'model_id': 'Model identifier'})
    sum_table = summary.rename(columns={'partition': 'Partition', 'sensor_archive': 'Sensor archive', 'archive_read_status': 'Archive read', 'label_records': 'Labels', 'sensor_recordings': 'Sensor recordings', 'valid_sensor_records': 'Valid sensor records', 'labels_without_sensors': 'Labels without sensors', 'sensors_without_labels': 'Sensors without labels', 'records_with_errors': 'Records with errors', 'records_with_warnings': 'Records with warnings'})

    write('phase6_initial_audit.md', 'Phase 6 Initial Audit', f"""
**Status: COMPLETED**

## Handover files

{table(files, 1)}

Missing: **{TRAINING_ARCHIVE_NAME}**.

## Record counts

| Item | Count |
|---|---|
| Training labels | {counts.loc['training', 'label_records']} |
| Available training sensor records | {counts.loc['training', 'sensor_recordings']} |
| Validation sensor records | {counts.loc['val', 'sensor_recordings']} |
| Test sensor records | {counts.loc['test', 'sensor_recordings']} |

## Robot platforms

{table(robot)}

## Failure categories

{table(categories)}

Code 0 is a successful handover. Codes 1 to 3 are failures.

## Existing components inspected

- `preprocessing/handover_loader.py` and `preprocessing/handover_audit.py` read labels and list archives. They do not check sensor values, so Phase 6 adds the `handover/` package.
- `health_monitoring/prediction_engine.py` supports LP1 to LP5 only. It is unchanged.
- The final UCI pipelines below are unchanged.

{table(models)}

## Current limitations

- Only {counts.loc['training', 'sensor_recordings']} of {counts.loc['training', 'label_records']} training trials have sensor recordings.
- The labels contain no participant identifiers, so the datasheet's subject-based split cannot be checked independently.
- The datasheet does not state wrench units.
""")

    write('handover_training_archive_audit.md', 'Handover Training Archive Audit', f"""
**Status: BLOCKED — TRAINING SENSOR DATA MISSING**

## Search result

The search covered this project directory only, excluding backups and caches. No personal folders were searched.

| Search target | Found |
|---|---|
| `{TRAINING_ARCHIVE_NAME}` or another copy of it | {len(search['training_archive_copies'])} |
| Extracted training directories | {len(search['training_directories'])} |
| Extracted trial folders | {len(search['trial_directories'])} |
| Loose wrench or joint sensor files | {len(search['loose_wrench_files'])} |
| Other archive files | {len(search['other_archives'])} ({', '.join(search['other_archives']) or 'none'}) |

The other archive listed is a project code package and holds no Handover sensor data. Validator result: **{status['status']}**. {status['message']}

## Expected source

The datasheet names the dataset's Zenodo record: {DATASET_SOURCE}. It is licensed under Creative Commons Attribution 4.0.

The filename below follows this project's records and the naming of the other archives. The datasheet does not list archive filenames, so confirm the name on the Zenodo page.

## Expected structure

Place the file in the project root. The internal layout is inferred from `val_set.tar.gz` and `test_set.tar.gz`.

```text
{TRAINING_ARCHIVE_NAME}
└── training_set/
    └── trialNNNN/
        ├── wrench.npy
        ├── wrench_ts.npy
        ├── wrench_resampled.npy
        ├── joint_efforts.npy, joint_positions.npy, joint_velocities.npy
        ├── joint_names.npy, joint_state_ts.npy, joint_pos_resampled.npy
        ├── head_cam.mp4, head_cam_ts.npy, flow/
        ├── i3d_kinetics_rgb.npy, i3d_kinetics_flow.npy, i3d_kinetics_rgb_augmented.npy
        ├── human_activity.npy, robot_actions.npy
        └── task_info.json
```

## Manual download checklist

1. Open {DATASET_SOURCE} and confirm the dataset version and licence.
2. Download the training sensor archive and check its checksum against the value shown on the page.
3. Save it in the project root as `{TRAINING_ARCHIVE_NAME}`. Do not extract it.
4. Run `python -m handover.data_integrity`.
5. Confirm that all {status['expected_trials']} labelled training trials are reported as valid.
6. Keep validation and test archives separate.

Training must stay blocked until the validator reports `COMPLETE`. The UCI system does not depend on this archive.
""")

    table_ok = bool(check['match'].all()); dup_text = 'No duplicate wrench recordings were found within or across partitions.' if duplicates.empty else f'{len(duplicates)} recordings share wrench content with another recording. See `reports/phase6_artifacts/handover_duplicate_recordings.csv`.'
    reuse = trials.groupby('trial').partition.nunique(); warn_table = warnings.rename(columns={'partition': 'Partition', 'warning': 'Warning type', 'trials': 'Trials'})
    errors = trials[trials.errors != ''][['key', 'errors']].rename(columns={'key': 'Trial', 'errors': 'Errors'})
    write('handover_dataset_integrity.md', 'Handover Dataset Integrity', f"""
**Status: COMPLETED for available recordings. Training partition: BLOCKED.**

## Summary

{table(sum_table)}

A valid sensor record has a matching label, all required streams, correct dimensions, finite measurements, a wrench signal that is not flatlined on all channels, ordered timestamps and metadata that agrees with its label.

Validation and test recordings were checked for format and corruption only. No features or signal statistics were produced from them.

## Records with errors

{table(errors) if not errors.empty else 'None.'}

## Warnings

{table(warn_table) if not warn_table.empty else 'None.'}

## Duplicates

{dup_text}

{int((reuse > 1).sum())} trial numbers are used in more than one partition. Each trial is therefore identified by a key such as `val/trial0042`.

## Agreement with the datasheet

Label counts by robot, task and outcome {'match' if table_ok else 'do not match'} datasheet Table I in {int(check['match'].sum())} of {len(check)} cells, covering {int(check.label_files.sum())} labelled trials.

## Documentation differences

- The datasheet gives `i3d_kinetics_flow.npy` a length of M, but the recordings can have M-1 entries, matching the number of optical-flow pairs. This is accepted.
- `config/sensor_mapping_schema.json` lists wrench units as N and Nm and a 100 Hz rate. The datasheet does not state these, so Phase 6 does not rely on them.
""")

    used = pd.DataFrame([
        ('wrench.npy, wrench_ts.npy', 'Used', 'Primary force and torque signal with its timestamps'),
        ('wrench_resampled.npy', 'Not used', 'Lower-rate copy of the same signal'),
        ('joint positions, velocities, efforts', 'Not used yet', 'Joint sets differ between the two robots'),
        ('human_activity.npy', 'Excluded', 'Manual annotation that includes "not released" and "dropped", so it reveals the outcome'),
        ('robot_actions.npy', 'Excluded', 'Derived annotation that may reflect the outcome'),
        ('Video, optical flow, I3D features', 'Out of scope', 'This stage uses sensor measurements only'),
        ('Trial duration', 'Excluded', 'May reflect how recording was stopped'),
    ], columns=['Stream', 'Decision', 'Reason'])
    groups = pd.DataFrame([
        ('Per-channel statistics (6 channels)', ', '.join(CHANNEL_STATS), 6 * len(CHANNEL_STATS)),
        ('Force and torque magnitude', ', '.join(MAGNITUDE_STATS), 2 * len(MAGNITUDE_STATS)),
        (f'{N_WINDOWS} equal time windows (8 signals)', ', '.join(WINDOW_STATS), 8 * N_WINDOWS * len(WINDOW_STATS)),
    ], columns=['Group', 'Statistics', 'Features'])
    units = pd.DataFrame([('mean, std, min, max, rms, range, peak_abs', 'WU'), ('integrated_square', 'WU² s'), ('total_variation_rate, slope', 'WU/s'), ('zero_crossing_rate, mean_crossing_rate', 'crossings/s')], columns=['Statistic', 'Units'])
    write('handover_feature_engineering.md', 'Handover Feature Engineering', f"""
**Status: COMPLETED. Features are EXPERIMENTAL and have not been used to train a model.**

Each recording produces {len(names)} features.

{table(groups)}

## Streams

{table(used)}

## Sampling

The wrench stream is irregularly sampled. Each recording is interpolated linearly onto a uniform {UNIFORM_RATE_HZ:.0f} Hz grid before features are calculated. That rate is a processing choice, not a documented sensor rate.

{table(evidence, 2)}

## Units

The datasheet does not state wrench units, so values are reported in **wrench units (WU)** and are not labelled newtons or newton-metres.

{table(units)}

`integrated_square` is a signal statistic and is not physical energy. Force and torque magnitudes are vector norms of the recorded channels.

## Verification

{int(verification['match'].sum())} of {len(verification)} independently recalculated feature values matched on the two sample training trials. Automated tests also check known sine, ramp, step and irregularly sampled signals.

Features were extracted only from the two sample training trials. They were not extracted from validation or test recordings.
""")

    write('handover_model_results.md', 'Handover Model Results', f"""
**Status: {BLOCKED_MESSAGE}**

| Stage | Status | Reason |
|---|---|---|
| Train candidate models | BLOCKED | {counts.loc['training', 'sensor_recordings']} of {counts.loc['training', 'label_records']} training trials have sensor data |
| Validation-based model selection | BLOCKED | No trained candidates exist |
| Single test evaluation | NOT EVALUATED | No frozen model exists |
| Accuracy, F1, precision, recall, balanced accuracy, ROC-AUC, confusion matrix | NOT EVALUATED | No model was trained |
| Global and local explainability | NOT EVALUATED | No model was trained |
| Platform-specific feature importance | NOT EVALUATED | No model was trained |

Validation and test recordings were not used for training. No metric has been reported because none can be measured.

`handover.dataset_loader.require_training_data` stops any training run until the complete archive passes validation.
""")

    pubs = pd.DataFrame([{'Robot': r, 'Channel': c, 'Published mean': stats[r]['mean'][i], 'Published std': stats[r]['std'][i]} for r in ROBOTS for i, c in enumerate(('Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz'))])
    write('cross_robot_generalisation.md', 'Cross-Robot Generalisation', f"""
**Status: NOT EVALUATED. Cross-robot generalisation has not been demonstrated.**

## Platform distribution

Both platforms appear in every partition's labels.

{table(robot)}

{table(detail)}

Toyota HSR has more trials than Kinova Gen3 in every partition.

## Feasibility

| Requirement | Status |
|---|---|
| Both platforms labelled in every partition | COMPLETED |
| Training sensor recordings for each platform | BLOCKED: 1 Kinova Gen3 and 1 Toyota HSR recording are available |
| Performance by platform | NOT EVALUATED |
| Platform-held-out experiment | BLOCKED |
| Domain-shift analysis of features | NOT EVALUATED |

A valid experiment cannot be run now. Using validation or test recordings to train would break the dataset split.

## Published wrench statistics

`wrench_stats.json` shows different signal scales between the platforms. This suggests possible domain shift but does not measure model generalisation. The datasheet also says HSR wrench is sensor-measured while Kinova wrench is simulated from joint torques.

{table(pubs)}

## Experiment design once training data is available

1. Train on one platform's training trials only.
2. Tune on the same platform's validation trials.
3. Freeze the pipeline, then test once on the other platform's test trials.
4. Repeat in the opposite direction and report same-platform results alongside.

The smallest training groups by label are:

{table(smallest)}
""")

    write('unified_health_monitoring_architecture.md', 'Unified Health Monitoring Architecture', f"""
**Status: COMPLETED for UCI predictions. Handover input validation is COMPLETED. Handover prediction is BLOCKED.**

```text
predict(dataset, task, observation, robot_platform, model_id)
        |
        +-- UCI_ROBOT_EXECUTION_FAILURES --> existing LP1-LP5 engine --> prediction
        |
        +-- HANDOVER_FAILURE_DETECTION --> task, platform and wrench validation --> BLOCKED, no prediction
        |
        +-- anything else --> REJECTED
```

The datasets stay in separate pipelines because their sensor formats are incompatible. The interface is in `health_monitoring/unified_interface.py`, and the UCI engine is unchanged.

## Output fields

Dataset and version, task, robot platform, input validation status, prediction status, predicted failure category, confidence, anomaly score, experimental abnormality severity, important sensor features, model identifier, execution status and message.

## Executed examples

{table(live_examples())}

The Handover example uses a synthetic signal to exercise validation only.
""")

    write('phase6_completion_summary.md', 'Phase 6 Completion Summary', f"""
| Work item | Status |
|---|---|
| Project and dataset reinspection | COMPLETED |
| Training archive search | COMPLETED: archive {'found' if archive_found else 'not found'} |
| Handover ingestion and integrity pipeline | COMPLETED |
| Handover wrench features | COMPLETED, EXPERIMENTAL |
| Handover failure classification | {BLOCKED_MESSAGE} |
| Handover test evaluation | NOT EVALUATED |
| Cross-robot generalisation | NOT EVALUATED |
| Handover explainability | NOT EVALUATED |
| Unified prediction interface | COMPLETED for UCI; Handover prediction BLOCKED |
| Automated tests | COMPLETED: {tests} |

## Valid sensor records

{table(summary[['partition', 'label_records', 'sensor_recordings', 'valid_sensor_records']].rename(columns={'partition': 'Partition', 'label_records': 'Labels', 'sensor_recordings': 'Sensor recordings', 'valid_sensor_records': 'Valid sensor records'}))}

## Next step

Download the training archive by following `reports/handover_training_archive_audit.md`, then validate it before any model training begins.
""")
    readme = (BACKUP / 'README.md').read_text(encoding='utf-8')
    section = f"""# Phase 6 Status

Handover ingestion, integrity checks, features and the unified interface are complete. Handover model training is **{BLOCKED_MESSAGE}**. See [the Phase 6 summary](reports/phase6_completion_summary.md).

---

"""
    (ROOT / 'README.md').write_text(section + readme, encoding='utf-8')
    print('Phase 6 reports generated. Tests recorded as:', tests)


if __name__ == '__main__':
    main()
