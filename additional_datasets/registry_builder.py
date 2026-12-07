"""Build the central dataset registry and model version manifest from saved results.

Run:  python -m additional_datasets.registry_builder
Writes data/metadata/dataset_registry.json, model_manifest.json and download_manifest.json.
"""
from __future__ import annotations

import hashlib
import json
import time

import joblib
import pandas as pd

from additional_datasets.catalog import CANDIDATES, COLUMNS
from additional_datasets.dataset_profiles import FAILURE_CATEGORIES, PROFILES
from additional_datasets.download_manifest import DOWNLOADS
from additional_datasets.evaluation import ARTIFACTS, PROCESSED, ROOT

METADATA = ROOT / 'data' / 'metadata'
REGISTRY = METADATA / 'dataset_registry.json'
MODEL_MANIFEST = METADATA / 'model_manifest.json'
LIFECYCLE = ('RESEARCHED', 'DOWNLOADED', 'EXTRACTED', 'VALIDATED', 'PREPROCESSED', 'TRAINED', 'EVALUATED', 'INTEGRATED', 'BLOCKED', 'REJECTED')
EXCLUDED_TASKS = {('additional_dataset_02', 'failure_diagnosis_known_settings'): 'Optimistic check only: the same recording settings appear in training and test.',
                  **{('additional_dataset_05', f'official_task_{t}'): 'Not served: the detector did not work reliably on operations unseen in training.' for t in (2, 4, 5, 6)}}
UCI_MACRO_F1 = {'LP1': 0.968, 'LP2': 0.486, 'LP3': 0.667, 'LP4': 0.948, 'LP5': 0.733}
REPORTS = {'additional_dataset_05': 'reports/phase8a_me_ad_evaluation.md'}
CANDIDATE_IDS = {'C01': 'additional_dataset_02', 'C02': 'additional_dataset_04', 'C03': 'additional_dataset_03', 'C04': 'additional_dataset_01', 'C05': 'additional_dataset_05'}
PROCESSED_LABELS = {'additional_dataset_01': ('features.csv', None), 'additional_dataset_02': ('features.parquet', None), 'additional_dataset_03': ('features.parquet', None), 'additional_dataset_04': ('features.parquet', None), 'additional_dataset_05': ('features.parquet', 'official_task_1')}


def sha256(path) -> str:
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]


def checksum_status() -> dict:
    path = METADATA / 'checksums.json'
    if not path.exists():
        return {}
    status = {}
    for row in json.loads(path.read_text(encoding='utf-8'))['files']:
        status.setdefault(row['dataset'], []).append(row['status'])
    return {k: 'VERIFIED' if all(s == 'VERIFIED' for s in v) else 'PROBLEM: ' + ', '.join(sorted(set(v))) for k, v in status.items()}


def dataset_version(dataset_id: str) -> str:
    status = json.loads((ROOT / 'data' / 'raw' / 'phase8a_download_status.json').read_text(encoding='utf-8'))[dataset_id]
    return text_hash(''.join(sorted(r['sha256'] for r in status)))


def module_version(module: str) -> str:
    return text_hash((ROOT / (module.replace('.', '/') + '.py')).read_text(encoding='utf-8'))


def task_versions(entry: dict, module: str, dataset_id: str, task: str) -> dict:
    path = ROOT / entry['model_path']
    bundle = joblib.load(path)
    return {'model_id': f'{dataset_id}:{task}:{entry["model_sha256"][:12]}', 'model_version': entry['model_sha256'][:12], 'feature_schema_version': text_hash('|'.join(bundle['features'])), 'feature_names': bundle['features'],
            'preprocessing_version': module_version(module), 'trained_at': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(path.stat().st_mtime)), 'training_configuration': {'algorithm': bundle['algorithm'], 'params': bundle.get('params', {})}}


def classification_entry(row) -> dict:
    metrics = {k.replace('test_', ''): getattr(row, k) for k in ('test_macro_f1', 'test_weighted_f1', 'test_accuracy', 'test_balanced_accuracy', 'test_macro_precision', 'test_macro_recall', 'test_roc_auc', 'test_macro_f1_ci95_low', 'test_macro_f1_ci95_high')}
    return {'task_type': 'classification', 'interface': 'registry_model', 'model_path': row.model_path, 'model_sha256': row.model_sha256, 'algorithm': row.selected_algorithm, 'feature_count': int(row.feature_count), 'classes': json.loads(row.classes), 'validation_method': row.validation_method, 'metrics': metrics}


def anomaly_entry(row, extra: dict) -> dict:
    metrics = {k: getattr(row, k) for k in ('precision', 'recall', 'f1', 'false_positive_rate', 'false_negative_rate', 'roc_auc')}
    metrics.update(extra.get((row.dataset_id, row.task), {}))
    return {'task_type': 'anomaly_detection', 'interface': 'registry_model', 'model_path': row.model_path, 'model_sha256': row.model_sha256, 'algorithm': row.detector, 'validation_method': row.validation_method, 'metrics': metrics}


def existing_entries() -> dict:
    phase7 = pd.read_csv(ROOT / 'reports' / 'phase7_artifacts' / 'test_metrics.csv').set_index('evaluation').loc['main_all_robots']
    manifest = json.loads((ROOT / 'models' / 'saved' / 'phase7' / 'frozen_manifest.json').read_text())
    uci = {task: {'task_type': 'classification', 'interface': 'unified_interface', 'model_path': f'models/saved/phase5/{task.lower()}_final_bundle.joblib', 'model_sha256': sha256(f'models/saved/phase5/{task.lower()}_final_bundle.joblib'),
                  'model_id': f'uci_robot_execution_failures:{task}', 'validation_method': 'Repeated nested group-aware cross-validation', 'metrics': {'macro_f1': value}} for task, value in UCI_MACRO_F1.items()}
    common = {'download_status': 'DOWNLOADED', 'lifecycle': list(LIFECYCLE[:8]), 'status': 'INTEGRATED'}
    return {
        'uci_robot_execution_failures': {**common, 'dataset_id': 'uci_robot_execution_failures', 'dataset_name': 'UCI Robot Execution Failures', 'source': 'https://archive.ics.uci.edu/dataset/138/robot+execution+failures', 'research_citation': 'Camarinha-Matos, L. M., Lopes, L. S., and Barata, J. Robot Execution Failures. UCI Machine Learning Repository.',
                                         'license': 'Listed on the UCI repository page', 'robot_platform': 'Not named in documentation', 'sensor_modalities': ['wrist force and torque'], 'sensor_format': '15 time steps by 6 force and torque channels, uncalibrated counts', 'usable_observations': 461,
                                         'failure_categories': 'LP1 to LP5 categories', 'data_location': 'data/raw/UCI_Robot_Failures', 'preprocessing_module': 'preprocessing.phase5_dataset', 'feature_schema': 'feature_engineering.corrected_features', 'evaluation_report': 'reports/phase5_completion_summary.md',
                                         'supported_tasks': uci, 'not_supported': {'future_failure_prediction': 'Windows are recorded after failure detection.'}, 'limitations': ['Small dataset.', 'Post-failure windows only.', 'Uncalibrated sensor counts.']},
        'handover_failure_detection': {**common, 'dataset_id': 'handover_failure_detection', 'dataset_name': 'Handover Failure Detection', 'source': 'https://zenodo.org/records/10708763', 'research_citation': 'Thoduka, Hochgeschwender, Gall and Ploeger, A Multimodal Handover Failure Detection Dataset and Baselines, ICRA 2024.',
                                       'license': 'CC BY 4.0', 'robot_platform': 'Toyota HSR, Kinova Gen3', 'sensor_modalities': ['wrist wrench'], 'sensor_format': 'Six-channel wrist wrench with timestamps', 'usable_observations': 575, 'failure_categories': ['no approach', 'no grasp or release', 'drop'],
                                       'data_location': 'training_set.tar.gz, val_set.tar.gz, test_set.tar.gz', 'preprocessing_module': 'handover.feature_extraction', 'feature_schema': 'handover.model_pipeline.MODEL_FEATURES', 'evaluation_report': 'reports/phase7_completion_summary.md',
                                       'supported_tasks': {'outcome_classification': {'task_type': 'classification', 'interface': 'unified_interface', 'model_path': 'models/saved/phase7/handover_models.joblib', 'model_sha256': manifest['bundle_sha256'], 'model_id': manifest['model_id'], 'algorithm': manifest['selected_candidate']['algorithm'],
                                                                                      'validation_method': 'Train on training partition, select on validation, one frozen test evaluation', 'metrics': {'macro_f1': float(phase7.macro_f1), 'accuracy': float(phase7.accuracy), 'macro_f1_ci95_low': float(phase7.macro_f1_ci95_low), 'macro_f1_ci95_high': float(phase7.macro_f1_ci95_high)}}},
                                       'not_supported': {'cross_robot_generalisation': 'Tested in Phase 7 and not demonstrated.'}, 'limitations': ['Wrench signals only.', 'Wrench units undocumented.', 'Weak performance across robots.']},
    }


def usable_observations(dataset_id: str) -> int:
    name, task = PROCESSED_LABELS[dataset_id]
    path = PROCESSED / dataset_id / name
    frame = pd.read_csv(path, usecols=['partition']) if name.endswith('.csv') else pd.read_parquet(path, columns=['partition'] + (['task'] if task else []))
    return int(len(frame if task is None else frame[frame.task == task]))


def build() -> dict:
    METADATA.mkdir(parents=True, exist_ok=True)
    results, anomalies = pd.read_csv(ARTIFACTS / 'model_results.csv'), pd.read_csv(ARTIFACTS / 'anomaly_results.csv')
    extra_path = ARTIFACTS / 'anomaly_extra_metrics.csv'
    extra = {(r.dataset_id, r.task): {'specificity': r.specificity, 'pr_auc': r.pr_auc} for r in pd.read_csv(extra_path).itertuples()} if extra_path.exists() else {}
    integrity = checksum_status()
    datasets, manifest = existing_entries(), []
    for dataset_id, profile in PROFILES.items():
        tasks = {r.task: classification_entry(r) for r in results[results.dataset_id == dataset_id].itertuples() if (dataset_id, r.task) not in EXCLUDED_TASKS}
        tasks.update({r.task: anomaly_entry(r, extra) for r in anomalies[(anomalies.dataset_id == dataset_id) & (anomalies.saved_primary_model)].itertuples() if (dataset_id, r.task) not in EXCLUDED_TASKS})
        for task, entry in tasks.items():
            versions = task_versions(entry, profile['preprocessing_module'], dataset_id, task)
            entry.update({k: v for k, v in versions.items() if k != 'feature_names'})
            manifest.append({'dataset_id': dataset_id, 'task': task, 'dataset_version': dataset_version(dataset_id), 'model_path': entry['model_path'], 'model_sha256': entry['model_sha256'], **{k: v for k, v in versions.items() if k != 'feature_names'},
                             'feature_count': len(versions['feature_names']), 'validation_method': entry['validation_method'], 'evaluation_report': REPORTS.get(dataset_id, 'reports/phase8a_model_results.md')})
        not_supported = {c: 'Not supported by the available labels or structure.' for c, v in profile['capabilities'].items() if v != 'SUPPORTED'}
        not_supported.update({t: reason for (d, t), reason in EXCLUDED_TASKS.items() if d == dataset_id})
        datasets[dataset_id] = {'dataset_id': dataset_id, 'dataset_name': profile['name'], 'source': profile['source'], 'research_citation': profile['citation'], 'license': profile['license'], 'download_status': 'DOWNLOADED', 'integrity_status': integrity.get(dataset_id, 'NOT CHECKED'),
                                'dataset_version': dataset_version(dataset_id), 'robot_platform': profile['robot'], 'sensor_modalities': [x.strip() for x in profile['sensor_format'].split(',')], 'sensor_format': profile['sensor_format'], 'usable_observations': usable_observations(dataset_id),
                                'failure_categories': FAILURE_CATEGORIES[dataset_id], 'data_location': f'data/raw/{dataset_id}/original', 'preprocessing_module': profile['preprocessing_module'], 'feature_schema': 'Feature names are stored in each model bundle and in model_manifest.json',
                                'evaluation_report': REPORTS.get(dataset_id, 'reports/phase8a_model_results.md'), 'lifecycle': list(LIFECYCLE[:8]) if tasks else list(LIFECYCLE[:7]), 'status': 'INTEGRATED' if tasks else 'EVALUATED',
                                'supported_tasks': tasks, 'not_supported': not_supported, 'limitations': profile['limitations']}
    catalog = pd.DataFrame(CANDIDATES, columns=COLUMNS)
    candidates = {r.candidate: {'dataset_name': r.dataset_name, 'official_source': r.official_source, 'priority': r.priority, 'decision': r.decision, 'reason': r.decision_reason,
                                'status': 'INTEGRATED' if r.decision == 'SELECTED' else ('BLOCKED' if r.decision == 'MANUAL DOWNLOAD' else ('REJECTED' if r.decision == 'REJECTED' else 'RESEARCHED')), 'registry_dataset_id': CANDIDATE_IDS.get(r.candidate)} for r in catalog.itertuples()}
    registry = {'version': 'phase8a', 'rule': 'Each model belongs to one dataset and task. Models are never combined across datasets.', 'status_values': list(LIFECYCLE), 'datasets': datasets, 'candidates': candidates}
    REGISTRY.write_text(json.dumps(registry, indent=2, default=float), encoding='utf-8')
    MODEL_MANIFEST.write_text(json.dumps({'models': manifest}, indent=2, default=float), encoding='utf-8')
    status = json.loads((ROOT / 'data' / 'raw' / 'phase8a_download_status.json').read_text(encoding='utf-8'))
    (METADATA / 'download_manifest.json').write_text(json.dumps({d: {'sources': DOWNLOADS[d], 'result': status.get(d, [])} for d in DOWNLOADS}, indent=2), encoding='utf-8')
    legacy = ROOT / 'config' / 'dataset_registry.json'
    if legacy.exists():
        legacy.unlink()
    return registry


if __name__ == '__main__':
    print({k: (v['status'], sorted(v['supported_tasks'])) for k, v in build()['datasets'].items()})
