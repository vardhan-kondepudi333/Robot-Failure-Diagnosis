import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from additional_datasets.catalog import EXTRA_COLUMNS, full_catalog
from additional_datasets.dataset_profiles import FAILURE_CATEGORIES, PROFILES, signal_group
from additional_datasets.evaluation import ARTIFACTS, PROCESSED, ROOT
from additional_datasets.registry_builder import LIFECYCLE, MODEL_MANIFEST, REGISTRY
from health_monitoring.registry_interface import DatasetRegistry, MultiDatasetPredictionInterface
from preprocessing.phase5_dataset import load_task

METADATA = ROOT / 'data' / 'metadata'


@pytest.fixture(scope='module')
def registry():
    return DatasetRegistry()


@pytest.fixture(scope='module')
def interface(registry):
    return MultiDatasetPredictionInterface(registry)


def observation(registry, interface, dataset_id, task):
    features = interface.features._bundle(registry.task(dataset_id, task))['features']
    name = 'features.csv' if dataset_id == 'additional_dataset_01' else 'features.parquet'
    table = pd.read_csv(PROCESSED / dataset_id / name) if name.endswith('csv') else pd.read_parquet(PROCESSED / dataset_id / name)
    return {f: float(table[f].iloc[-1]) for f in features}


SERVED = [(d, t) for d in sorted(PROFILES) for t in sorted(json.loads(REGISTRY.read_text(encoding='utf-8'))['datasets'][d]['supported_tasks'])]


# Metadata files and integrity
def test_metadata_files_exist():
    assert all((METADATA / n).is_file() for n in ('dataset_registry.json', 'download_manifest.json', 'checksums.json', 'model_manifest.json'))


def test_every_raw_file_checksum_is_verified():
    data = json.loads((METADATA / 'checksums.json').read_text(encoding='utf-8'))
    assert data['summary']['files'] == 56 and data['summary']['verified'] == 56 and {r['status'] for r in data['files']} == {'VERIFIED'}


def test_zip_archives_passed_crc_tests():
    data = json.loads((METADATA / 'checksums.json').read_text(encoding='utf-8'))
    zips = [r for r in data['files'] if r['path'].endswith('.zip')]
    assert len(zips) == 2 and all(r['archive_test'].startswith('PASSED') for r in zips)


def test_download_manifest_covers_every_additional_dataset():
    manifest = json.loads((METADATA / 'download_manifest.json').read_text(encoding='utf-8'))
    assert set(manifest) == set(PROFILES) and all(r['status'] == 'DOWNLOADED' for v in manifest.values() for r in v['result'])


def test_legacy_registry_copy_was_removed():
    assert not (ROOT / 'config' / 'dataset_registry.json').exists()


# Registry lifecycle
def test_integrated_datasets_have_completed_every_stage(registry):
    for dataset_id in registry.integrated_dataset_ids():
        assert registry.dataset(dataset_id)['lifecycle'] == list(LIFECYCLE[:8])
    assert len(registry.integrated_dataset_ids()) == 7


def test_candidates_carry_valid_statuses(registry):
    statuses = {c['status'] for c in registry.candidates.values()}
    assert len(registry.candidates) == 14 and statuses <= set(LIFECYCLE) and {'BLOCKED', 'REJECTED', 'INTEGRATED'} <= statuses


def test_downloaded_is_not_the_same_as_integrated(registry):
    assert all(v['supported_tasks'] for v in registry.entries.values() if v['status'] == 'INTEGRATED')


def test_registry_entries_have_required_fields(registry):
    required = {'dataset_id', 'dataset_name', 'source', 'research_citation', 'license', 'download_status', 'robot_platform', 'sensor_modalities', 'sensor_format', 'feature_schema', 'usable_observations', 'failure_categories', 'supported_tasks', 'preprocessing_module', 'evaluation_report', 'limitations'}
    for dataset_id in registry.dataset_ids():
        assert required <= set(registry.dataset(dataset_id))


def test_additional_datasets_report_verified_integrity(registry):
    assert all(registry.dataset(d)['integrity_status'] == 'VERIFIED' for d in PROFILES)


def test_usable_observation_counts_match_processed_data(registry):
    assert {d: registry.dataset(d)['usable_observations'] for d in PROFILES} == {'additional_dataset_01': 7355, 'additional_dataset_02': 2122, 'additional_dataset_03': 28641, 'additional_dataset_04': 1500, 'additional_dataset_05': 120}


def test_failure_categories_come_from_profiles(registry):
    assert all(registry.dataset(d)['failure_categories'] == FAILURE_CATEGORIES[d] for d in PROFILES)


# Model versioning
def test_manifest_matches_registry_and_model_files(registry):
    models = json.loads(MODEL_MANIFEST.read_text(encoding='utf-8'))['models']
    assert len(models) == sum(len(registry.dataset(d)['supported_tasks']) for d in PROFILES)
    for m in models:
        assert hashlib.sha256((ROOT / m['model_path']).read_bytes()).hexdigest() == m['model_sha256'] and registry.task(m['dataset_id'], m['task'])['model_version'] == m['model_version']


def test_feature_schema_version_tracks_ordered_feature_names():
    for m in json.loads(MODEL_MANIFEST.read_text(encoding='utf-8'))['models']:
        features = joblib.load(ROOT / m['model_path'])['features']
        assert hashlib.sha256('|'.join(features).encode()).hexdigest()[:12] == m['feature_schema_version'] and len(features) == m['feature_count']


# Catalogue
def test_catalogue_has_every_requested_field():
    frame = full_catalog()
    assert set(EXTRA_COLUMNS) <= set(frame.columns) and frame[EXTRA_COLUMNS].notna().all().all() and len(frame) == 14


def test_comparison_csv_matches_catalogue():
    assert pd.read_csv(ROOT / 'reports' / 'phase8a_dataset_comparison.csv').shape == full_catalog().shape


# Verification and leakage
def test_every_reported_result_was_reproduced():
    repro = pd.read_csv(ARTIFACTS / 'verification_result_reproduction.csv')
    assert len(repro) == 16 and repro.reproduced.all() and repro.refit_predictions_identical.dropna().astype(bool).all()


def test_saved_features_were_rebuilt_from_raw_data():
    rebuilt = pd.read_csv(ARTIFACTS / 'verification_feature_rebuild.csv')
    assert len(rebuilt) == 5 and rebuilt.features_reproduced.all()


def test_no_test_row_duplicates_a_training_row():
    checks = json.loads((ARTIFACTS / 'leakage_checks.json').read_text())
    assert not any(checks['test_rows_matching_a_training_row'].values()) and checks['kuka_window_overlap']['overlapping_pairs_crossing_partitions'] == 0


def test_preprocessing_was_fitted_on_training_rows_only():
    assert all(json.loads((ARTIFACTS / 'leakage_checks.json').read_text())['imputer_fitted_on_training_rows_only'].values())


def test_extra_anomaly_metrics_are_bounded():
    extra = pd.read_csv(ARTIFACTS / 'anomaly_extra_metrics.csv')
    assert len(extra) == 10 and extra[['specificity', 'pr_auc']].apply(lambda c: c.between(0, 1)).all().all()


def test_explanations_were_computed_on_validation_data_for_served_models():
    signals = pd.read_csv(ARTIFACTS / 'explain_signal_importance.csv')
    assert 'failure_diagnosis_known_settings' not in set(signals.task) and len(signals.groupby(['dataset_id', 'task'])) == 5


@pytest.mark.parametrize('dataset_id,name,group', [('additional_dataset_01', 'Current_J1_roll_mean', 'Current_J1'), ('additional_dataset_02', 'motor_torque_6_rms', 'motor_torque'), ('additional_dataset_03', 'joint4_diff_std', 'joint4'),
                                                   ('additional_dataset_04', 'actual_TCP_force_2_max', 'actual_TCP_force'), ('additional_dataset_05', 'joint3_tau_mean', 'joint3')])
def test_signal_grouping(dataset_id, name, group):
    assert signal_group(dataset_id, name) == group


# Unified prediction interface
@pytest.mark.parametrize('dataset_id,task', SERVED)
def test_every_served_task_returns_a_complete_response(registry, interface, dataset_id, task):
    entry = registry.task(dataset_id, task)
    result = interface.predict(dataset_id, task, observation(registry, interface, dataset_id, task), model_id=entry['model_id'])
    assert result['prediction_status'] == 'COMPLETED' and result['input_validation_status'] == 'VALID' and result['model_version'] == entry['model_version'] and result['dataset_version']
    assert result['severity_status'] == 'NOT SUPPORTED' and result['severity_index'] is None
    if entry['task_type'] == 'anomaly_detection':
        assert result['anomaly_result']['is_anomaly'] == (result['anomaly_result']['anomaly_score'] > result['anomaly_result']['threshold'])
    else:
        assert result['predicted_class'] in entry['classes'] and (result['prediction_confidence'] is None or 0 <= result['prediction_confidence'] <= 1)


def test_probability_models_return_local_explanations(registry, interface):
    result = interface.predict('additional_dataset_03', 'contact_classification', observation(registry, interface, 'additional_dataset_03', 'contact_classification'))
    assert result['important_features'] and {'signal', 'effect'} <= set(result['important_features'][0])


def test_wrong_model_identifier_is_rejected(registry, interface):
    result = interface.predict('additional_dataset_04', 'screw_failure_diagnosis', observation(registry, interface, 'additional_dataset_04', 'screw_failure_diagnosis'), model_id='other')
    assert result['prediction_status'] == 'REJECTED' and 'Unknown model' in result['message']


def test_wrong_robot_platform_is_rejected(registry, interface):
    result = interface.predict('additional_dataset_03', 'contact_classification', observation(registry, interface, 'additional_dataset_03', 'contact_classification'), robot_platform='Toyota HSR')
    assert result['prediction_status'] == 'REJECTED' and 'does not match' in result['message']


@pytest.mark.parametrize('dataset_id,task', [('unknown', 'task'), ('additional_dataset_03', 'anomaly_detection'), ('additional_dataset_05', 'official_task_2')])
def test_unsupported_requests_are_rejected_without_crashing(interface, dataset_id, task):
    result = interface.predict(dataset_id, task, {})
    assert result['prediction_status'] == 'REJECTED' and result['predicted_class'] is None and result['message']


def test_invalid_observation_is_rejected(interface):
    result = interface.predict('additional_dataset_03', 'contact_classification', {'x': float('nan')})
    assert result['input_validation_status'] == 'REJECTED' and result['prediction_status'] == 'REJECTED'


def test_uci_requests_are_routed_to_the_existing_engine(interface):
    result = interface.predict('uci_robot_execution_failures', 'LP1', load_task('LP1').matrices[30])
    assert result['prediction_status'] == 'COMPLETED' and result['predicted_class'] and result['severity_status'] == 'EXPERIMENTAL' and result['anomaly_result'] is not None


def test_handover_requests_are_routed_to_the_frozen_model(interface):
    t = np.arange(0, 6, .01); w = np.cumsum(np.random.default_rng(3).normal(size=(t.size, 6)), axis=0) * .01
    result = interface.predict('handover_failure_detection', 'outcome_classification', {'wrench': w, 'timestamps': t, 'handover_task': 'R2H'}, robot_platform='Toyota HSR')
    assert result['prediction_status'] == 'COMPLETED' and result['model_id'].startswith('HANDOVER-') and 0 <= result['prediction_confidence'] <= 1


def test_handover_request_without_task_is_rejected(interface):
    assert interface.predict('handover_failure_detection', 'outcome_classification', {'wrench': [], 'timestamps': []})['prediction_status'] == 'REJECTED'
