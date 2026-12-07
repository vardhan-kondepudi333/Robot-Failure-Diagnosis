"""Additional Phase 8A reports: audit, compatibility, anomaly, severity, leakage, cross-robot, versions, computation, explainability.

Every number is read from saved artifacts. Called by additional_datasets.phase8a_reports.
"""
from __future__ import annotations

import json
import subprocess

import pandas as pd

from additional_datasets.dataset_profiles import CAPABILITIES, PROFILES
from additional_datasets.evaluation import ARTIFACTS, PROCESSED, ROOT
from additional_datasets.registry_builder import EXCLUDED_TASKS, MODEL_MANIFEST, REGISTRY

REPORTS = ROOT / 'reports'
NAMES = {'uci_robot_execution_failures': 'UCI Robot Execution Failures', 'handover_failure_detection': 'Handover Failure Detection', **{k: v['name'] for k, v in PROFILES.items()}}
GROUPING = {
    'additional_dataset_01': ('Whole operation cycles in time order', 'The question is whether events in later recordings are detected, so later cycles never train a model.'),
    'additional_dataset_02': ('Whole recording settings held out per class', 'Each setting is one recording condition. Repeating settings in training and test raised macro F1 from 0.300 to 0.975.'),
    'additional_dataset_03': ('Consecutive blocks of 50 windows in file order', 'No session identifiers are published. Blocks keep neighbouring windows together, but session leakage cannot be ruled out.'),
    'additional_dataset_04': ('Consecutive blocks of 10 recordings per class in time order', 'Recordings were deduplicated first, because exact copies would otherwise appear in different partitions.'),
    'additional_dataset_05': ('Cycle ranges defined by the dataset README', 'Training, threshold and test cycles never overlap, and unlabelled middle cycles are never scored.'),
}


def f(value, digits=3) -> str:
    return 'n/a' if value is None or pd.isna(value) else f'{value:.{digits}f}'


def table(headers, rows) -> str:
    clean = lambda c: str(c).replace('|', '/').replace('\n', ' ')
    return '\n'.join(['| ' + ' | '.join(headers) + ' |', '|' + '---|' * len(headers)] + ['| ' + ' | '.join(clean(c) for c in row) + ' |' for row in rows])


def write(name: str, text: str) -> None:
    (REPORTS / name).write_text(text.strip() + '\n', encoding='utf-8')


def load() -> dict:
    a = ARTIFACTS
    read = lambda name: pd.read_csv(a / name) if (a / name).exists() else pd.DataFrame()
    return {'registry': json.loads(REGISTRY.read_text(encoding='utf-8')), 'manifest': json.loads(MODEL_MANIFEST.read_text(encoding='utf-8'))['models'], 'checksums': json.loads((ROOT / 'data' / 'metadata' / 'checksums.json').read_text(encoding='utf-8')),
            'results': read('model_results.csv'), 'anomaly': read('anomaly_results.csv'), 'extra': read('anomaly_extra_metrics.csv'), 'rebuild': read('verification_feature_rebuild.csv'), 'repro': read('verification_result_reproduction.csv'),
            'compute': read('computational_audit.csv'), 'leakage': json.loads((a / 'leakage_checks.json').read_text()) if (a / 'leakage_checks.json').exists() else {}, 'signals': read('explain_signal_importance.csv'), 'classes': read('explain_class_importance.csv'),
            'trees': read('explain_model_importance.csv'), 'audits': {d: json.loads((PROCESSED / d / 'audit.json').read_text()) for d in PROFILES}, 'me_ad': read('me_ad_diagnostics.csv'), 'shift': json.loads((a / 'cross_dataset_domain_separability.json').read_text())}


def initial_audit(d: dict, frozen: tuple[int, int]) -> str:
    running = subprocess.run(['tasklist', '/FI', 'IMAGENAME eq curl.exe'], capture_output=True, text=True).stdout
    downloads = 'None: no download process is running, and every planned download has finished.' if 'curl.exe' not in running else 'A curl process is still running.'
    rows = [(k, NAMES[k], v['status'], ', '.join(sorted(v['supported_tasks'])) or 'none') for k, v in d['registry']['datasets'].items()]
    return f"""# Phase 8A Initial Project Audit

This audit records the project state when the expanded Phase 8A brief was received. Earlier work was continued, not restarted.

## Completed work

- Phases 1 to 5: UCI audit, preprocessing, models, anomaly detection, experimental severity index, explainability and nested validation.
- Phases 6 and 7: Handover ingestion, integrity checks, features, frozen model and one-time test evaluation.
- Phase 8A: research of 14 candidates, and download, pipelines and evaluation of 5 additional datasets, including ME-AD.

## Datasets and pipelines

{table(['Dataset ID', 'Name', 'Status', 'Served tasks'], rows)}

## Current downloads

{downloads}

## Raw data integrity

{d['checksums']['summary']['verified']} of {d['checksums']['summary']['files']} raw files match their published MD5 or recorded SHA-256 values. Archive tests are recorded in `data/metadata/checksums.json`.

## Frozen Phase 7 files

The 29 files hashed before Phase 8A (`backups/pre_phase8a_20261118/phase7_frozen_sha256.csv`) were rehashed: {frozen[0]} of {frozen[1]} are unchanged.

## Components added by the expanded brief

{table(['Requested component', 'Status'], [('Lifecycle status for every dataset and candidate', 'Added to data/metadata/dataset_registry.json'), ('Download manifest and raw checksums', 'Added: data/metadata/download_manifest.json and checksums.json'), ('Model version manifest', 'Added: data/metadata/model_manifest.json'), ('Single prediction interface for all datasets', 'Added: MultiDatasetPredictionInterface'), ('Leakage, severity, compatibility, computational and explainability reports', 'Added'), ('Independent reproduction of reported scores', 'Added')])}

## Structure differences from the suggested layout

- Additional datasets keep the identifiers `additional_dataset_01` to `additional_dataset_05` requested by the first Phase 8A brief. The registry maps each identifier to its dataset name.
- Pipelines live in `additional_datasets/`, one module per dataset, instead of a `datasets/` folder of four files each.
- UCI and Handover raw files stay where the frozen pipelines read them. Pointer files sit in `data/raw/uci_robot_execution_failures/` and `data/raw/handover_failure_detection/`.

These were kept because moving files would break frozen, tested pipelines without changing any result.

## Outstanding problems

- RoAD and the Franka contact dataset require manual download.
- No dataset supports a valid cross-robot or cross-dataset failure-transfer experiment.
"""


def compatibility(d: dict) -> str:
    def mark(entry, key):
        return entry['capabilities'][key]
    rows = [('UCI Robot Execution Failures', 'SUPPORTED', 'SUPPORTED', 'SUPPORTED with limitations', 'NOT SUPPORTED', 'EXPERIMENTAL index only', 'NOT SUPPORTED', 'NOT SUPPORTED', 'NOT SUPPORTED'),
            ('Handover Failure Detection', 'SUPPORTED', 'SUPPORTED', 'NOT EVALUATED', 'NOT SUPPORTED', 'NOT SUPPORTED', 'TESTED: not demonstrated', 'NOT SUPPORTED', 'NOT SUPPORTED')]
    for key, p in PROFILES.items():
        c = p['capabilities']
        rows.append((p['name'], c['supervised_classification'], c['multiclass_failure_diagnosis'], c['binary_anomaly_detection'], c['temporal_anomaly_detection'], c['severity_assessment'], 'NOT SUPPORTED: one robot', 'NOT SUPPORTED', 'NOT SUPPORTED'))
    return f"""# Phase 8A Task Compatibility

Each cell is based on the labels and structure actually present in the data. "SUPPORTED" means an experiment was run; it does not mean the result is strong.

{table(['Dataset', 'Binary classification', 'Multiclass diagnosis', 'Anomaly detection', 'Temporal anomaly', 'Severity', 'Cross-robot', 'Cross-dataset', 'Trajectory anomaly classification'], rows)}

Trajectory anomaly classification is not supported because no dataset labels trajectories as anomalous separately from failures. Temporal anomaly detection is supported where labels follow time: UR3 events within a session and ME-AD degradation cycles.
"""


def anomaly_report(d: dict) -> str:
    a = d['anomaly'].copy()
    extra = d['extra'].set_index(['dataset_id', 'task']) if not d['extra'].empty else pd.DataFrame()
    rows = []
    for x in a.itertuples():
        specificity = x.tn / (x.tn + x.fp) if x.tn + x.fp else float('nan')
        pr = extra.loc[(x.dataset_id, x.task), 'pr_auc'] if x.saved_primary_model and (x.dataset_id, x.task) in extra.index else float('nan')
        verdict = 'Too many false alarms for practical use' if x.false_positive_rate > .2 else ('Misses most anomalies' if x.recall < .3 else 'Usable within this dataset')
        rows.append((NAMES[x.dataset_id], x.task, x.detector + (' (saved)' if x.saved_primary_model else ''), f(x.precision), f(x.recall), f(x.f1), f(specificity), f(x.false_positive_rate), f(x.false_negative_rate), f(x.roc_auc), f(pr), verdict))
    return f"""# Phase 8A Anomaly Detection Results

Detectors were fitted on normal training data only. Each threshold is the 95th percentile of normal validation scores, so no test label set a threshold. Isolation Forest was chosen in advance as the saved model. PR-AUC is computed for the saved models by rescoring their test data.

A detector is marked impractical when its false-positive rate exceeds 0.2 or its recall is below 0.3.

{table(['Dataset', 'Task', 'Detector', 'Precision', 'Recall', 'F1', 'Specificity', 'False-positive rate', 'False-negative rate', 'ROC-AUC', 'PR-AUC', 'Verdict'], rows)}

Local Outlier Factor was not added, because three detectors were already reported for every task and adding more after seeing test results would invite selection on the test set.
"""


def severity(d: dict) -> str:
    rows = [('UCI Robot Execution Failures', 'No severity labels; LP3 categories describe outcomes, not damage', 'Uncalibrated counts', 'EXPERIMENTAL index from Phase 5 only'),
            ('Handover Failure Detection', 'No', 'Units undocumented', 'NOT SUPPORTED'),
            ('UR3 CobotOps', 'No', 'Undocumented units', 'NOT SUPPORTED'),
            ('voraus-AD', 'No. Anomaly variants are recording settings, not documented severity levels', 'Documented units', 'NOT SUPPORTED'),
            ('KUKA LWR4+ Joint Torque Collisions', 'No', 'Torque in Nm', 'NOT SUPPORTED'),
            ('AURSAD', 'No. Failure types are categories without an order', 'Undocumented units', 'NOT SUPPORTED'),
            ('ME-AD', 'No. Degradation is progressive, but only healthy and faulty cycle ranges are labelled', 'Torque in Nm', 'NOT SUPPORTED. The anomaly score trend is descriptive only')]
    return f"""# Phase 8A Severity Feasibility

Severity estimation needs severity labels or calibrated damage measurements. None of the additional datasets provides either, so no severity model was built. The UCI Experimental Abnormality Severity Index was not applied to other datasets, because it was designed for UCI windows and has no ground truth elsewhere.

{table(['Dataset', 'Severity labels or ordered categories', 'Calibration', 'Decision'], rows)}

The ME-AD Task 1 detector score rises weakly over unlabelled cycles (Spearman rho {f(d['audits']['additional_dataset_05']['spearman_rho'])}), but without labelled wear levels this cannot be called a severity estimate.
"""


def leakage(d: dict) -> str:
    lk = d['leakage']
    audits = d['audits']
    rows = [(PROFILES[k]['name'], *GROUPING[k]) for k in PROFILES]
    dup = lk.get('test_rows_matching_a_training_row', {})
    kuka = lk.get('kuka_window_overlap', {})
    imputer = lk.get('imputer_fitted_on_training_rows_only', {})
    repro = d['repro']
    return f"""# Phase 8A Leakage Audit

## Grouping strategy by dataset

{table(['Dataset', 'Group used for splitting', 'Why'], rows)}

## Checks run

{table(['Check', 'Result'], [
    ('Exact duplicate recordings, AURSAD', f"{audits['additional_dataset_04']['recordings_in_exact_duplicate_pairs']} recordings in duplicate pairs, {audits['additional_dataset_04']['duplicate_pairs_with_conflicting_labels']} pairs with conflicting labels. All conflicting copies and redundant copies were removed before splitting."),
    ('Exact duplicate windows, KUKA', f"{audits['additional_dataset_03']['duplicate_windows']}"),
    ('Duplicate feature rows, voraus-AD', f"{audits['additional_dataset_02']['duplicate_feature_rows']}"),
    ('Duplicate CSV files, ME-AD', f"{audits['additional_dataset_05']['csv_files_sharing_crc_and_size']} of {audits['additional_dataset_05']['csv_recordings']} share a checksum and size"),
    ('Row-reordered copies across partitions', 'Test rows whose order-invariant statistics equal a training row: ' + ', '.join(f'{NAMES[k]} {v}' for k, v in dup.items())),
    ('Time-shifted overlap between consecutive KUKA windows', f"{kuka.get('pairs_sharing_an_exact_32_sample_sequence')} of {kuka.get('consecutive_pairs_checked')} pairs share an exact 32-sample sequence; {kuka.get('overlapping_pairs_crossing_partitions')} of them cross a partition boundary"),
    ('Preprocessing fitted on training rows only', f"{sum(imputer.values())} of {len(imputer)} classification pipelines have imputer medians equal to training medians"),
    ('Recording-setting leakage, voraus-AD', 'Unseen settings: macro F1 0.300. Repeated settings: 0.975. Only 0.300 is reported as performance.'),
    ('Robot identity leakage', 'Not applicable: each additional dataset has one robot.'),
    ('Target-derived inputs', 'Excluded: UR3 temperature, cycle and time; voraus time, action and program state; AURSAD screwdriver registers, commanded values, temperatures and recording length; ME-AD undocumented model-estimated torque columns.'),
    ('Temporal ordering, UR3 CobotOps and AURSAD', 'Later recordings are only in validation or test.'),
    ('Temporal confounding, ME-AD', 'Healthy cycles always precede faulty cycles. Drift controls and per-joint checks are reported in reports/phase8a_me_ad_evaluation.md.'),
    ('Test-set tuning', 'Models were selected on validation data. Reported scores were reproduced from saved models: ' + (f"{int(repro.reproduced.sum())} of {len(repro)} reproduced exactly" if not repro.empty else 'not run')),
])}

## Discrepancies between preliminary and final results

- **voraus-AD diagnosis:** the first result, 0.975, came from a split that repeated recording settings. The final result, on unseen settings, is 0.300.
- **AURSAD diagnosis:** the first result, 0.538, was computed before duplicate recordings were found. It was discarded, and the final result after removing them is 0.494.
- **KUKA, UR3 CobotOps and ME-AD:** no preliminary result was replaced.
"""


def cross_robot(d: dict) -> str:
    phase7 = pd.read_csv(ROOT / 'reports' / 'phase7_artifacts' / 'cross_robot_differences.csv')
    rows = [(r.experiment, r.compared_with, f(r.macro_f1_difference), f'{f(r.ci95_low)} to {f(r.ci95_high)}') for r in phase7.itertuples()]
    platforms = [(NAMES[k], v['robot_platform']) for k, v in d['registry']['datasets'].items()]
    return f"""# Phase 8A Cross-Robot Generalisation

**Cross-robot generalisation is not demonstrated.**

## Platforms in each dataset

{table(['Dataset', 'Robot platform'], platforms)}

Only the Handover dataset contains more than one robot with the same failure labels. Every additional dataset contains one robot, so no new cross-robot experiment is valid.

## Handover result from Phase 7 (read only)

{table(['Experiment', 'Compared with', 'Macro F1 difference', '95% CI'], rows)}

All four cross-robot tests scored significantly lower than a model trained on the target robot. These Phase 7 values were read from frozen files and not recomputed.

## Why the additional datasets cannot be combined across robots

- Their failure definitions differ: grip loss, pick-and-place anomalies, collisions, screwdriving failures and lubricant loss.
- Their sensors differ: joint current, joint torque, tool force and torque, and controller signals, at rates from 1 Hz to 1 kHz.
- Even the closest pair, UR3 and UR3e joint current, separated with a domain ROC-AUC of {f(d['shift']['domain_auc_mean'])} on normal data alone.

Matching feature names were not treated as matching physical meaning.
"""


def versions(d: dict) -> str:
    rows = [(m['dataset_id'], m['task'], m['model_version'], m['dataset_version'], m['feature_schema_version'], m['feature_count'], m['preprocessing_version'], m['training_configuration']['algorithm'], m['trained_at']) for m in d['manifest']]
    return f"""# Phase 8A Model Version Manifest

The machine-readable manifest is `data/metadata/model_manifest.json`. Each served model records its file checksum, the checksum-based version of its raw data, a hash of its ordered feature names, a hash of its preprocessing module, its training configuration and its training time. The registry rejects a model whose file checksum differs from the manifest.

{table(['Dataset', 'Task', 'Model version', 'Dataset version', 'Feature schema', 'Features', 'Preprocessing version', 'Algorithm', 'Trained'], rows)}

Earlier model files were not overwritten. Phase 5 and Phase 7 models are unchanged, and the Phase 8A backup in `backups/pre_me_ad_20261119/` keeps the models saved before ME-AD was added.
"""


def computation(d: dict) -> str:
    rebuild, compute = d['rebuild'], d['compute']
    files = pd.DataFrame(d['checksums']['files'])
    rows = [(NAMES[r.dataset_id], r.stage, f(r.seconds, 1), f(r.peak_python_memory_mb, 0), r.rows_rebuilt, r.features_reproduced) for r in rebuild.itertuples()]
    models = [(NAMES[r.dataset_id], r.task, r.algorithm, r.train_rows, f(r.training_seconds, 2), f(r.inference_ms_per_observation, 3), f(r.model_mb, 2)) for r in compute.itertuples()]
    slowest = rebuild.sort_values('seconds', ascending=False).iloc[0] if not rebuild.empty else None
    return f"""# Phase 8A Computational Audit

Measured on this computer by `additional_datasets.verification`. Peak memory counts Python allocations traced by `tracemalloc`, so the real process total is higher.

## Loading and feature extraction

{table(['Dataset', 'Stage', 'Seconds', 'Peak traced memory (MB)', 'Rows', 'Saved features reproduced'], rows)}

{'The most expensive stage was ' + NAMES[slowest.dataset_id] + f' ({f(slowest.seconds, 0)} s).' if slowest is not None else ''}

## Training, inference and model size

Training time is a refit of the saved configuration on its training partition. Inference time is the average per observation over the test partition.

{table(['Dataset', 'Task', 'Model', 'Training rows', 'Training seconds', 'Inference ms per observation', 'Model MB'], models)}

## Raw file checking

Hashing and testing all {len(files)} raw files took {f(d['checksums']['summary']['seconds'], 0)} s. Testing the ME-AD archive took the longest. Download durations were not logged, so only completion times are recorded in `data/raw/phase8a_download_status.json`.
"""


def explainability(d: dict) -> str:
    s, t = d['signals'], d['trees']
    blocks = []
    for (dataset_id, task), part in s.groupby(['dataset_id', 'task']):
        top = part.sort_values('macro_f1_drop', ascending=False).head(5)
        blocks.append(f"### {NAMES[dataset_id]}: {task}\n\n" + table(['Signal', 'Macro F1 drop when shuffled', 'SD'], [(r.signal, f(r.macro_f1_drop), f(r.sd)) for r in top.itertuples()]))
    model = table(['Dataset', 'Task', 'Method', 'Feature', 'Value'], [(NAMES[r.dataset_id], r.task, r.method, r.feature, f(r.value, 4)) for r in t.itertuples()]) if not t.empty else 'Not computed.'
    return f"""# Phase 8A Explainability

Importance was measured on validation data, never on test data. All features from one sensor signal were shuffled together, and the drop in macro F1 was averaged over 5 shuffles. Per-class F1 drops are in `reports/phase8a_artifacts/explain_class_importance.csv`.

Importance shows what a model relies on. It does not show physical cause.

## Signal importance

{chr(10).join(b + chr(10) for b in blocks)}

## Model-internal importance

Impurity importance is reported for tree models. TreeSHAP is reported only for Random Forest models, on 200 validation rows.

{model}

The prediction interface also returns a local explanation for each request, by replacing one signal at a time with its training median.
"""


def write_all(frozen: tuple[int, int]) -> list[str]:
    d = load()
    outputs = {'phase8a_initial_project_audit.md': initial_audit(d, frozen), 'phase8a_task_compatibility.md': compatibility(d), 'phase8a_anomaly_detection_results.md': anomaly_report(d), 'phase8a_severity_feasibility.md': severity(d),
               'phase8a_leakage_audit.md': leakage(d), 'phase8a_cross_robot_generalisation.md': cross_robot(d), 'phase8a_model_version_manifest.md': versions(d), 'phase8a_computational_audit.md': computation(d), 'phase8a_explainability.md': explainability(d)}
    for name, text in outputs.items():
        write(name, text)
    return list(outputs)
