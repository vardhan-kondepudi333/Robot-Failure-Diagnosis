"""Generate Phase 8A dataset documents and reports from saved results.

Run:  python -m additional_datasets.phase8a_reports
"""
from __future__ import annotations

import hashlib
import json
import re

import pandas as pd

from additional_datasets.catalog import COLUMNS, full_catalog
from additional_datasets.phase8a_extended_reports import write_all as write_extended
from additional_datasets.cross_dataset import EXPERIMENTS, PROFILES as COMPATIBILITY
from additional_datasets.dataset_profiles import CAPABILITIES, PROFILES
from additional_datasets.evaluation import ARTIFACTS, PROCESSED, ROOT
from additional_datasets.registry_builder import EXCLUDED_TASKS, REGISTRY

REPORTS = ROOT / 'reports'
RAW = ROOT / 'data' / 'raw'
README_MARK = '<!-- phase8a-status -->'
TASK_NOTES = {
    ('additional_dataset_01', 'grip_lost'): 'Accuracy is inflated by rare events, so use macro F1.',
    ('additional_dataset_01', 'protective_stop'): 'Accuracy is inflated by rare events, so use macro F1.',
    ('additional_dataset_02', 'failure_diagnosis_unseen_settings'): 'Primary diagnosis result. Whole recording settings are unseen during training.',
    ('additional_dataset_02', 'failure_diagnosis_known_settings'): 'OPTIMISTIC CHECK ONLY. Do not quote this as performance.',
    ('additional_dataset_03', 'contact_classification'): 'Probably optimistic: the source has no session identifiers.',
    ('additional_dataset_04', 'screw_failure_diagnosis'): 'Measured after removing duplicate and conflicting recordings.',
}


def f(value, digits=3) -> str:
    return 'n/a' if pd.isna(value) else f'{value:.{digits}f}'


def table(headers, rows) -> str:
    clean = lambda c: str(c).replace('|', '/').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '|' + '---|' * len(headers)] + ['| ' + ' | '.join(clean(c) for c in row) + ' |' for row in rows])


def write(name: str, text: str) -> None:
    (REPORTS / name).write_text(text.strip() + '\n', encoding='utf-8')


def load() -> dict:
    tables = {'additional_dataset_01': pd.read_csv(PROCESSED / 'additional_dataset_01' / 'features.csv', usecols=['is_anomaly', 'grip_lost', 'protective_stop', 'partition', 'group'])}
    tables['additional_dataset_02'] = pd.read_parquet(PROCESSED / 'additional_dataset_02' / 'features.parquet', columns=['is_anomaly', 'category_name', 'partition', 'group'])
    tables['additional_dataset_03'] = pd.read_parquet(PROCESSED / 'additional_dataset_03' / 'features.parquet', columns=['label', 'partition', 'group'])
    tables['additional_dataset_04'] = pd.read_parquet(PROCESSED / 'additional_dataset_04' / 'features.parquet', columns=['label', 'is_anomaly', 'partition', 'group'])
    me_ad = pd.read_parquet(PROCESSED / 'additional_dataset_05' / 'features.parquet', columns=['task', 'label', 'is_anomaly', 'partition', 'group'])
    tables['additional_dataset_05'] = me_ad[me_ad.task == 'official_task_1'].drop(columns='task')
    return {'tables': tables, 'me_ad_diagnostics': pd.read_csv(ARTIFACTS / 'me_ad_diagnostics.csv'), 'audits': {d: json.loads((PROCESSED / d / 'audit.json').read_text()) for d in PROFILES}, 'results': pd.read_csv(ARTIFACTS / 'model_results.csv'), 'anomaly': pd.read_csv(ARTIFACTS / 'anomaly_results.csv'),
            'status': json.loads((RAW / 'phase8a_download_status.json').read_text(encoding='utf-8')), 'registry': json.loads(REGISTRY.read_text(encoding='utf-8')), 'shift': pd.read_csv(ARTIFACTS / 'cross_dataset_channel_shift.csv'),
            'domain': json.loads((ARTIFACTS / 'cross_dataset_domain_separability.json').read_text()), 'catalog': full_catalog()}


def label_distribution(dataset_id: str, frame: pd.DataFrame) -> dict:
    if dataset_id == 'additional_dataset_01':
        return {'normal': int((~frame.is_anomaly).sum()), 'grip_lost': int(frame.grip_lost.sum()), 'protective_stop': int(frame.protective_stop.sum())}
    column = 'category_name' if dataset_id == 'additional_dataset_02' else 'label'
    return {str(k): int(v) for k, v in frame[column].value_counts().items()}


def counts(dataset_id: str, frame: pd.DataFrame) -> tuple[int, int]:
    abnormal = int((frame.label != 'free_motion').sum()) if dataset_id == 'additional_dataset_03' else int(frame.is_anomaly.sum())
    return len(frame) - abnormal, abnormal


def missing_text(dataset_id: str, audit: dict) -> str:
    return {'additional_dataset_01': f"{audit.get('rows_removed_missing')} rows removed", 'additional_dataset_02': f"{audit.get('missing_signal_values')} missing signal values", 'additional_dataset_03': '0: every window was checked for non-finite values', 'additional_dataset_04': f"{audit.get('rows_with_missing_values')} rows", 'additional_dataset_05': f"{audit.get('rows_with_missing_values')} rows in {audit.get('recordings_parsed')} parsed recordings"}[dataset_id]


def duplicate_text(dataset_id: str, audit: dict) -> str:
    return {'additional_dataset_01': f"{audit.get('exact_duplicates')} exact rows", 'additional_dataset_02': f"{audit.get('duplicate_feature_rows')} duplicate feature rows", 'additional_dataset_03': f"{audit.get('duplicate_windows')} duplicate windows",
            'additional_dataset_04': f"{audit.get('recordings_in_exact_duplicate_pairs')} recordings in exact duplicate pairs; {audit.get('duplicate_pairs_with_conflicting_labels')} pairs had conflicting labels; {audit.get('recordings_after_duplicate_removal')} recordings kept",
            'additional_dataset_05': f"{audit.get('csv_files_sharing_crc_and_size')} of {audit.get('csv_recordings')} CSV files share a checksum and size; {audit.get('duplicate_parsed_recordings')} duplicates among parsed recordings"}[dataset_id]


def integrity_section(dataset_id: str, d: dict) -> str:
    profile, frame, audit = PROFILES[dataset_id], d['tables'][dataset_id], d['audits'][dataset_id]
    normal, abnormal = counts(dataset_id, frame)
    rows = [('Records used', len(frame)), ('Normal observations', normal), ('Abnormal observations', abnormal), ('Label distribution', json.dumps(label_distribution(dataset_id, frame))), ('Robot platform', profile['robot']), ('Sensor channels', profile['sensor_format']),
            ('Sampling rate', profile['sampling_rate']), ('Missing values', missing_text(dataset_id, audit)), ('Duplicate records', duplicate_text(dataset_id, audit)), ('Trial identifiers', profile['trial_ids']), ('Temporal structure', profile['temporal']), ('Calibration', profile['calibration']), ('Units', profile['units']),
            ('Official partitions', profile['official_split']), ('Partitions used', json.dumps({k: int(v) for k, v in frame.partition.value_counts().items()}))]
    capability = [(c.replace('_', ' '), profile['capabilities'][c]) for c in CAPABILITIES]
    return f"## {profile['name']} (`{dataset_id}`)\n\n{table(['Check', 'Result'], rows)}\n\n### Supported experiments\n\n{table(['Experiment', 'Status'], capability)}"


def write_dataset_documents(d: dict) -> None:
    for dataset_id, profile in PROFILES.items():
        folder = RAW / dataset_id
        files = d['status'][dataset_id]
        verified = 'published MD5 checksum and file size' if all(r['md5_verified'] for r in files) else 'file size where published, plus a recorded SHA-256 hash'
        (folder / 'README.md').write_text(f"# {profile['name']}\n\n**Source:** {profile['source']}\n\n**Citation:** {profile['citation']}\n\n**Licence:** {profile['license']}\n\n**Robot:** {profile['robot']}\n\n**Sensors:** {profile['sensor_format']}\n\n## Download information\n\n{len(files)} file(s), {sum(r['bytes'] for r in files) / 1e9:.2f} GB, downloaded from the official source and verified using the {verified}. Original files are kept unchanged in `original/`.\n\n## Pipeline\n\n`python -m {profile['preprocessing_module']}`\n\n## Limitations\n\n" + '\n'.join(f'- {x}' for x in profile['limitations']) + '\n', encoding='utf-8')
        (folder / 'DATA_DICTIONARY.md').write_text(f"# Data Dictionary: {profile['name']}\n\n{table(['Field', 'Meaning', 'Use in this project'], profile['dictionary'])}\n\n**Units:** {profile['units']}\n\n**Engineered features:** {profile['features']}\n", encoding='utf-8')
        (folder / 'INTEGRITY_REPORT.md').write_text('# Integrity Report\n\n' + integrity_section(dataset_id, d) + '\n\n## Files\n\n' + table(['File', 'Bytes', 'SHA-256', 'Published MD5 verified'], [(r['file'], r['bytes'], r['sha256'], r['md5_verified']) for r in files]) + '\n', encoding='utf-8')
    for name, text in (('uci_robot_execution_failures', 'The original files stay in `data/raw/UCI_Robot_Failures/` so that existing pipelines keep working.'), ('handover_failure_detection', 'The original archives stay in the project root (`training_set.tar.gz`, `val_set.tar.gz`, `test_set.tar.gz` and label archives) so that the frozen Phase 7 pipeline keeps working.')):
        (RAW / name).mkdir(exist_ok=True)
        (RAW / name / 'README.md').write_text(f'# {name}\n\n{text}\n', encoding='utf-8')


def frozen_check() -> tuple[int, int]:
    saved = pd.read_csv(ROOT / 'backups' / 'pre_phase8a_20261118' / 'phase7_frozen_sha256.csv', encoding='utf-8-sig')
    same = sum(hashlib.sha256((ROOT / r.path).read_bytes()).hexdigest().upper() == r.sha256 for r in saved.itertuples())
    return same, len(saved)


def existing_audit() -> str:
    packages = ['preprocessing', 'feature_engineering', 'models', 'evaluation', 'anomaly_detection', 'severity_estimation', 'explainable_ai', 'health_monitoring', 'handover', 'tests']
    modules = [(p, len(list((ROOT / p).glob('*.py')))) for p in packages]
    models = sorted(p.relative_to(ROOT).as_posix() for folder in ('phase5', 'phase7') for p in (ROOT / 'models' / 'saved' / folder).iterdir())
    return f"""# Phase 8A Existing Dataset Audit

The project was inspected before Phase 8A changed anything. A backup is stored in `backups/pre_phase8a_20261118/`, including SHA-256 hashes of the frozen Phase 7 files.

## Existing datasets

{table(['Dataset', 'Location', 'Records', 'Status'], [('UCI Robot Execution Failures', 'data/raw/UCI_Robot_Failures', '463 raw records in LP1 to LP5 (461 after quarantine)', 'Complete'), ('Handover Failure Detection', 'Project root archives', '589 trials (575 usable)', 'Complete')])}

The existing raw files were not moved, because the frozen pipelines read them from these locations. Pointer files were added in `data/raw/uci_robot_execution_failures/` and `data/raw/handover_failure_detection/`.

## Existing results

{table(['Pipeline', 'Validation', 'Macro F1'], [('UCI LP1', 'Nested CV', '0.968'), ('UCI LP2', 'Nested CV', '0.486'), ('UCI LP3', 'Nested CV', '0.667'), ('UCI LP4', 'Nested CV', '0.948'), ('UCI LP5', 'Nested CV', '0.733'), ('Handover outcomes', 'Frozen test evaluation', '0.487')])}

## Code inspected

{table(['Package', 'Python modules'], modules)}

## Saved models preserved

{chr(10).join(f'- `{m}`' for m in models)}

## Interfaces and validation

- `health_monitoring/unified_interface.py` serves UCI and Handover predictions.
- `handover/archive_validator.py`, `handover/data_integrity.py` and `preprocessing/validation.py` validate existing data.
- The test suite had 313 passing tests before Phase 8A.
"""


def research(d: dict) -> str:
    c = d['catalog']
    summary = table(['ID', 'Dataset', 'Robot', 'Signals', 'Licence', 'Priority', 'Decision', 'Reason'], c[['candidate', 'dataset_name', 'robot_platform', 'sensor_types', 'license', 'priority', 'decision', 'decision_reason']].values.tolist())
    details = '\n\n'.join(f"### {r.candidate}: {r.dataset_name}\n\n" + table(['Field', 'Value'], [(k.replace('_', ' '), getattr(r, k)) for k in c.columns[2:]]) for r in c.itertuples())
    return f"""# Phase 8A Dataset Research

{len(c)} candidates were reviewed using official repositories, project pages and original papers. "Not verified" means the fact could not be confirmed from an official source. The complete table is in `reports/phase8a_dataset_comparison.csv`.

## Summary

{summary}

## Selection

{int((c.decision == 'SELECTED').sum())} datasets were selected because they provide real robot signals, failure or anomaly labels, open access and enough documentation. ME-AD also contains pickle files, which are unsafe to load from a downloaded archive, so its pipeline reads only the raw CSV files.

## Candidate details

{details}
"""


def download_status(d: dict) -> str:
    rows = [(PROFILES[k]['name'], len(v), f"{sum(r['bytes'] for r in v) / 1e9:.2f} GB", 'DOWNLOADED' if all(r['status'] == 'DOWNLOADED' for r in v) else 'FAILED', 'Published MD5 and size' if all(r['md5_verified'] for r in v) else ('Published size and recorded SHA-256' if k == 'additional_dataset_02' else 'Recorded SHA-256 only (no checksum published)')) for k, v in d['status'].items()]
    other = d['catalog'][~d['catalog'].decision.isin(['SELECTED', 'MANUAL DOWNLOAD'])]
    return f"""# Phase 8A Download Status

## Successfully downloaded

{table(['Dataset', 'Files', 'Size', 'Status', 'Verification'], rows)}

## Requires manual download

{table(['Dataset', 'Official link', 'Procedure'], [('Physical Human-Robot Contact Detection', 'https://doi.org/10.17632/ctw2256phb.2', 'Open the Mendeley Data page, confirm the licence, then download the files. The page returned HTTP 500 during this phase.'), ('RoAD', 'https://iris.polito.it/handle/11583/2982400', 'Read the paper or contact the authors for the official release link. No link could be verified.')])}

## Not downloaded

{table(['Dataset', 'Decision', 'Reason'], other[['dataset_name', 'decision', 'decision_reason']].values.tolist())}
"""


def model_results(d: dict) -> str:
    r = d['results']
    rows = [(PROFILES[x.dataset_id]['name'], x.task, x.selected_algorithm, x.test_rows, f(x.test_macro_f1), f'{f(x.test_macro_f1_ci95_low)} to {f(x.test_macro_f1_ci95_high)}', f(x.test_weighted_f1), f(x.test_accuracy), f(x.test_balanced_accuracy), f(x.test_macro_precision), f(x.test_macro_recall), f(x.test_roc_auc), f(x.baseline_majority_macro_f1)) for x in r.itertuples()]
    notes = [(PROFILES[x.dataset_id]['name'], x.task, TASK_NOTES[(x.dataset_id, x.task)], x.validation_method) for x in r.itertuples()]
    a = d['anomaly']
    anomaly = [(PROFILES[x.dataset_id]['name'], x.detector + (' (saved)' if x.saved_primary_model else ''), x.test_rows, f(x.precision), f(x.recall), f(x.f1), f(x.false_positive_rate), f(x.false_negative_rate), f(x.roc_auc), f(x.mean_auroc_across_anomaly_types)) for x in a.itertuples()]
    matrices = []
    for x in r.itertuples():
        if (x.dataset_id, x.task) in EXCLUDED_TASKS:
            continue
        m = pd.read_csv(ARTIFACTS / f'confusion_{x.dataset_id}_{x.task}.csv', index_col=0)
        matrices.append(f"### {PROFILES[x.dataset_id]['name']}: {x.task}\n\n" + table(['True class'] + [c.replace('predicted: ', '') for c in m.columns], [[i.replace('true: ', '')] + list(row) for i, row in zip(m.index, m.to_numpy())]))
    return f"""# Phase 8A Model Results

**Scores from different datasets must not be compared to rank models.** Each dataset has its own robot, labels, class balance and validation design.

Candidates were Logistic Regression, RBF SVM, Random Forest, Extra Trees, Gradient Boosting and KNN. Each model was fitted on training data, selected by validation macro F1, and scored once on test data. Confidence intervals resample whole groups.

## Classification

{table(['Dataset', 'Task', 'Model', 'Test rows', 'Macro F1', 'Macro F1 95% CI', 'Weighted F1', 'Accuracy', 'Balanced accuracy', 'Precision', 'Recall', 'ROC-AUC', 'Majority macro F1'], rows)}

## How to read each result

{table(['Dataset', 'Task', 'Note', 'Validation'], notes)}

## Anomaly detection

Detectors were fitted on normal training data, and each threshold is the 95th percentile of normal validation scores. All detectors are shown. Isolation Forest was chosen in advance as the saved model, so test results did not select a detector.

{table(['Dataset', 'Detector', 'Test rows', 'Precision', 'Recall', 'F1', 'False-positive rate', 'False-negative rate', 'ROC-AUC', 'Mean ROC-AUC by anomaly type'], anomaly)}

On voraus-AD, the detectors with high recall also flag most normal samples, which shows that normal behaviour shifts between the training setting and later recordings.

## Confusion matrices

{chr(10).join(x + chr(10) for x in matrices)}

Phase 7 Handover data, models and results were not used for any Phase 8A training or tuning.
"""


def feature_report() -> str:
    sections = '\n\n'.join(f"## {p['name']}\n\n- **Module:** `{p['preprocessing_module']}`\n- **Features:** {p['features']}\n- **Units:** {p['units']}\n- **Cleaning and leakage controls:** see the data dictionary in `data/raw/{d}/DATA_DICTIONARY.md`.\n\n" + table(['Field', 'Meaning', 'Use'], p['dictionary']) for d, p in PROFILES.items())
    return f"""# Phase 8A Feature Engineering

Each dataset has its own loader and features, because their sensors, rates and units differ. Existing UCI and Handover feature code was not reused for these datasets. No sensor value was converted to physical units, and values are only described in physical units where the source documents them.

{sections}
"""


def cross_report(d: dict) -> str:
    profile_rows = [(k, v['robot'], v['signals'], v['rate'], v['labels']) for k, v in COMPATIBILITY.items()]
    shift = [(r.channel, f(r.ur3_mean), f(r.aursad_mean), f(r.ur3_std), f(r.aursad_std), f(r.wasserstein_in_pooled_std)) for r in d['shift'].itertuples()]
    return f"""# Phase 8A Cross-Dataset Evaluation

**No cross-dataset failure model was trained.** No two datasets share both a robot and a failure definition, so transfer results would not be scientifically valid.

## Compatibility review

{table(['Dataset', 'Robot', 'Signals', 'Rate', 'Failure labels'], profile_rows)}

## Experiment status

{table(['Experiment', 'Status', 'Reason'], EXPERIMENTS)}

## Measured sensor-domain shift: UR3 and UR3e joint current

Normal operation only, using one instantaneous sample per second from each dataset. The tasks and payloads differ, so this measures dataset shift and does not isolate a robot-model effect.

{table(['Channel', 'UR3 mean', 'UR3e mean', 'UR3 SD', 'UR3e SD', 'Wasserstein distance (pooled SD)'], shift)}

A classifier separated the two recordings with group-aware ROC-AUC **{f(d['domain']['domain_auc_mean'])}** (SD {f(d['domain']['domain_auc_sd'])}, {d['domain']['folds']} folds). A value near 0.5 would indicate similar distributions. This shows a large shift, so these feature vectors should not be pooled.

Cross-robot generalisation is **not demonstrated** by Phase 8A.
"""


def registry_report(d: dict) -> str:
    rows = []
    for dataset_id, e in d['registry']['datasets'].items():
        for task, t in e['supported_tasks'].items():
            score = t['metrics'].get('macro_f1', t['metrics'].get('roc_auc'))
            rows.append((dataset_id, e['dataset_name'], e['robot_platform'], task, t['task_type'], e['preprocessing_module'], t['model_path'], f(score), 'macro F1' if 'macro_f1' in t['metrics'] else 'ROC-AUC'))
    return f"""# Phase 8A Dataset Registry

The registry is stored in `data/metadata/dataset_registry.json` and is read through `health_monitoring/registry_interface.py`. `MultiDatasetPredictionInterface` is the single entry point: it routes each request to exactly one registered pipeline and returns the predicted class, confidence, anomaly result, severity status, local explanation, input validation status, dataset version and model version. Each dataset and candidate carries a lifecycle status from RESEARCHED to INTEGRATED, or BLOCKED or REJECTED. It records each dataset's source, robot, sensor format, tasks, preprocessing module, feature schema, model path, model hash, validation method, metrics and limitations. Each model hash is checked before loading.

**Rule:** {d['registry']['rule']}

{table(['Dataset ID', 'Name', 'Robot', 'Task', 'Type', 'Preprocessing', 'Model', 'Score', 'Metric'], rows)}

UCI and Handover remain served by `health_monitoring/unified_interface.py`. The dashboard has not been built.
"""


def summary(d: dict, tests: str, frozen: tuple[int, int]) -> str:
    r, a = d['results'], d['anomaly']
    primary = r[~r.apply(lambda x: (x.dataset_id, x.task) in EXCLUDED_TASKS, axis=1)]
    rows = [(PROFILES[x.dataset_id]['name'], x.task, x.selected_algorithm, f(x.test_macro_f1), f'{f(x.test_macro_f1_ci95_low)} to {f(x.test_macro_f1_ci95_high)}') for x in primary.itertuples()]
    detect = [(PROFILES[x.dataset_id]['name'], x.task, f(x.precision), f(x.recall), f(x.false_positive_rate), f(x.roc_auc)) for x in a[a.saved_primary_model].itertuples()]
    audit = d['audits']['additional_dataset_04']
    decisions = [(x.dataset_name, x.priority, x.decision) for x in d['catalog'].itertuples()]
    return f"""# Phase 8A Completion Summary

| Work item | Status |
|---|---|
| Existing project audit and backup | COMPLETED |
| Dataset research ({len(d['catalog'])} candidates) | COMPLETED |
| Datasets downloaded and integrated | COMPLETED: {len(PROFILES)} |
| Dataset-specific pipelines | COMPLETED |
| Model training and evaluation | COMPLETED |
| Cross-dataset failure transfer | NOT SUPPORTED |
| Cross-robot generalisation | NOT DEMONSTRATED |
| Sensor-domain shift analysis | COMPLETED for UR3 and UR3e |
| Dataset registry | COMPLETED |
| Automated tests | COMPLETED: {tests} |
| Phase 7 frozen files unchanged | {frozen[0]} of {frozen[1]} verified |
| Raw file checksums | {d['checksum_summary']} |
| Independent reproduction of reported scores | {d['reproduction_summary']} |
| Leakage audit | COMPLETED |
| Severity estimation | NOT SUPPORTED by any additional dataset |
| Explainability | COMPLETED on validation data |
| Dashboard | NOT STARTED, as instructed |

## Classification results

{table(['Dataset', 'Task', 'Model', 'Test macro F1', '95% CI'], rows)}

## Anomaly detection with the saved Isolation Forest

{table(['Dataset', 'Task', 'Precision', 'Recall', 'False-positive rate', 'ROC-AUC'], detect)}

## Main scientific findings

1. **voraus-AD:** diagnosis looks excellent when recording settings repeat, but falls sharply on unseen settings. Only the unseen-settings result should be quoted.
2. **AURSAD:** the source contains {audit['recordings_in_exact_duplicate_pairs']} recordings in exact duplicate pairs, and {audit['duplicate_pairs_with_conflicting_labels']} pairs have conflicting labels. These were removed before modelling.
3. **KUKA LWR4+:** the very high score is probably optimistic, because no session identifiers exist.
4. **UR3 CobotOps:** unsupervised detectors perform poorly, while supervised event detection is moderate.
5. **ME-AD:** in-distribution scores are high, but joints unrelated to the fault separate the cycles equally well, and detectors fail on unseen operations. See `reports/phase8a_me_ad_evaluation.md`.
6. **Cross-dataset:** no valid failure-transfer experiment exists among these datasets.

## All candidates

{table(['Dataset', 'Priority', 'Decision'], decisions)}

## Scientific limitations

- Every additional dataset covers one robot setup.
- Scores cannot be compared across datasets.
- No severity labels exist in the additional datasets.
- Models detect or classify events and do not predict failures in advance.
- voraus-AD is licensed for non-commercial use only.
"""


def me_ad_report(d: dict) -> str:
    a = d['anomaly'][d['anomaly'].dataset_id == 'additional_dataset_05']
    rows = [(x.task.replace('official_task_', 'Task '), x.detector + (' (saved)' if x.saved_primary_model else ''), f(x.precision), f(x.recall), f(x.f1), f(x.false_positive_rate), f(x.roc_auc)) for x in a.itertuples()]
    m = d['me_ad_diagnostics']
    joints = [(x.task.replace('official_task_', 'Task '), *[f(getattr(x, f'joint{j}_roc_auc')) for j in range(1, 7)], f(x.healthy_drift_control_auc)) for x in m.itertuples()]
    audit = d['audits']['additional_dataset_05']
    return f"""# ME-AD Evaluation

**Status: COMPLETED. The results do not prove that the joint 3 fault itself was detected.**

ME-AD records a Mitsubishi RV-7FM arm while lubricant gradually escapes from the joint 3 actuator. The pipeline read {audit['recordings_parsed']} raw CSV recordings directly from the archive. It loaded {audit['pickle_files_loaded']} pickle files and executed {audit['scripts_executed']} archive scripts.

## Design

- **Labels:** the README defines the first 70 cycles of each operation as healthy and the last 50 as faulty. Other cycles have no label.
- **Training:** cycles 1 to 20 of the task's training operations.
- **Threshold:** the 95th percentile of normal scores from cycles 21 to 30 of the training operations.
- **Test:** healthy cycles 31 to 70 and the last 50 faulty cycles of the task's test operations.
- **Difference from the source tasks:** cycles 21 to 30 set the threshold, so the healthy test set has 40 cycles instead of 50.

## Results

{table(['Task', 'Detector', 'Precision', 'Recall', 'F1', 'False-positive rate', 'ROC-AUC'], rows)}

Tasks 1, 3 and 7 test the same operations used in training. Tasks 2, 4, 5 and 6 test unseen operations. Isolation Forest was chosen in advance as the saved model, so test results did not select a detector.

## Controls

{table(['Task', 'Joint 1', 'Joint 2', 'Joint 3', 'Joint 4', 'Joint 5', 'Joint 6', 'Healthy drift control'], joints)}

Joint columns show the ROC-AUC of an Isolation Forest given only that joint's features. The drift control compares healthy cycles 46 to 70 with healthy cycles 21 to 45, so a value near 0.5 means little drift among healthy cycles.

## Interpretation

- Task 1 reaches ROC-AUC 1.000, but joints 4 and 6 reach the same score, so the separation is not specific to joint 3.
- Healthy cycles always precede faulty cycles, so warm-up, wear and other time effects cannot be fully separated from the induced fault.
- Detectors do not transfer reliably to unseen operations. Tasks 2, 4, 5 and 6 are therefore not served by the registry.
- On Task 1, the saved detector's score rises weakly across {audit['trend_cycles']} unlabelled intermediate cycles (Spearman rho {f(audit['spearman_rho'])}). This is descriptive and is not a remaining useful life estimate.

## Data notes

- The README describes 24 CSV columns, while the files contain {36}. Columns 25 to 36 are undocumented in the README and were excluded.
- The Zenodo record lists CC BY-SA 4.0, while the licence section inside the archive is an unfilled placeholder. Helper scripts carry confidential copyright headers and were neither run nor copied. Confirm the licence with the authors before redistributing this data.
"""


def update_readme(d: dict) -> None:
    path = ROOT / 'README.md'
    text = path.read_text(encoding='utf-8')
    section = f"""{README_MARK}
# Phase 8A Status

Five additional public robot datasets were integrated: UR3 CobotOps, voraus-AD, KUKA LWR4+ collisions, AURSAD and ME-AD. Each has its own pipeline, models and limitations. Cross-dataset failure transfer is not supported by these data. See [the Phase 8A summary](reports/phase8a_completion_summary.md).

---

"""
    if README_MARK in text:
        text = text[text.index('---', text.index(README_MARK)) + 3:].lstrip('\n')
    path.write_text(section + text, encoding='utf-8')


def main() -> None:
    d = load()
    write_dataset_documents(d)
    d['catalog'].to_csv(REPORTS / 'phase8a_dataset_comparison.csv', index=False)
    write('phase8a_existing_dataset_audit.md', existing_audit())
    write('phase8a_dataset_research.md', research(d))
    write('phase8a_download_status.md', download_status(d))
    write('phase8a_dataset_integrity.md', '# Phase 8A Dataset Integrity\n\n' + '\n\n'.join(integrity_section(k, d) for k in PROFILES))
    write('phase8a_feature_engineering.md', feature_report())
    write('phase8a_model_results.md', model_results(d))
    write('phase8a_cross_dataset_evaluation.md', cross_report(d))
    write('phase8a_dataset_registry.md', registry_report(d))
    write('phase8a_me_ad_evaluation.md', me_ad_report(d))
    results = REPORTS / 'phase8a_test_results.txt'
    tests = ', '.join(re.findall(r'\d+ (?:failed|passed|skipped|errors?|warnings?)', results.read_text(encoding='utf-8').strip().splitlines()[-1])) if results.exists() else 'NOT RUN'
    frozen = frozen_check()
    checks = json.loads((ROOT / 'data' / 'metadata' / 'checksums.json').read_text(encoding='utf-8'))['summary']
    d['checksum_summary'] = f"{checks['verified']} of {checks['files']} files VERIFIED"
    repro_path = ARTIFACTS / 'verification_result_reproduction.csv'
    repro = pd.read_csv(repro_path) if repro_path.exists() else pd.DataFrame()
    d['reproduction_summary'] = f"{int(repro.reproduced.sum())} of {len(repro)} results reproduced from saved models" if not repro.empty else 'NOT RUN'
    extended = write_extended(frozen)
    write('phase8a_completion_summary.md', summary(d, tests, frozen) + '\n## Reports\n\n' + '\n'.join(f'- `reports/{n}`' for n in sorted([p.name for p in REPORTS.glob('phase8a_*') if p.is_file()] + [n for n in extended if not (REPORTS / n).exists()])))
    update_readme(d)
    print('Reports written. Tests:', tests, '| Phase 7 files unchanged:', frozen)


if __name__ == '__main__':
    main()
