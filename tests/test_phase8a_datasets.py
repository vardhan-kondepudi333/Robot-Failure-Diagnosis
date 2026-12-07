import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from additional_datasets import aursad, cross_dataset, kuka_collisions as kuka, ur3_cobotops as ur3, voraus_ad as voraus
from additional_datasets.catalog import CANDIDATES, COLUMNS
from additional_datasets.dataset_profiles import CAPABILITIES, PROFILES
from additional_datasets.evaluation import (ARTIFACTS, PROCESSED, ROOT, PartitionError, anomaly_scores, check_partitions, classification_scores, group_bootstrap, make_model)
from additional_datasets.registry_builder import EXCLUDED_TASKS
from health_monitoring.registry_interface import (DatasetRegistry, InvalidObservationError, RegistryPredictionInterface, UnsupportedDatasetError, UnsupportedTaskError)

ADDITIONAL = sorted(PROFILES)


@pytest.fixture(scope='module')
def registry():
    return DatasetRegistry()


@pytest.fixture(scope='module')
def interface(registry):
    return RegistryPredictionInterface(registry)


@pytest.fixture(scope='module')
def tables():
    return {'additional_dataset_01': pd.read_csv(PROCESSED / 'additional_dataset_01' / 'features.csv'), **{d: pd.read_parquet(PROCESSED / d / 'features.parquet') for d in ADDITIONAL[1:]}}


def partition_frame(train=('a',), val=('b',), test=('c',)):
    rows = [(p, g, l) for p, groups in (('train', train), ('val', val), ('test', test)) for g in groups for l in (0, 1)]
    return pd.DataFrame(rows, columns=['partition', 'group', 'label'])


def observation_for(table, bundle_features):
    return {name: float(table[name].iloc[0]) for name in bundle_features}


# Dataset discovery and research records
def test_registry_lists_every_dataset(registry):
    assert registry.dataset_ids() == sorted(ADDITIONAL + ['handover_failure_detection', 'uci_robot_execution_failures'])


@pytest.mark.parametrize('dataset_id', ADDITIONAL)
def test_raw_dataset_folder_has_required_documents(dataset_id):
    folder = ROOT / 'data' / 'raw' / dataset_id
    assert (folder / 'original').is_dir() and all((folder / name).is_file() for name in ('README.md', 'DATA_DICTIONARY.md', 'INTEGRITY_REPORT.md'))


def test_download_status_records_every_verified_file():
    status = json.loads((ROOT / 'data' / 'raw' / 'phase8a_download_status.json').read_text(encoding='utf-8'))
    records = [r for v in status.values() for r in v]
    assert len(records) == 26 and all(r['status'] == 'DOWNLOADED' for r in records)
    assert all(r['md5_verified'] for d in ('additional_dataset_03', 'additional_dataset_04', 'additional_dataset_05') for r in status[d])


def test_small_raw_file_matches_recorded_hash():
    status = json.loads((ROOT / 'data' / 'raw' / 'phase8a_download_status.json').read_text(encoding='utf-8'))
    record = status['additional_dataset_01'][0]
    assert hashlib.sha256(ur3.RAW_ZIP.read_bytes()).hexdigest() == record['sha256']


def test_catalog_has_enough_candidates_with_decisions():
    frame = pd.DataFrame(CANDIDATES, columns=COLUMNS)
    assert len(frame) >= 12 and frame.candidate.is_unique and set(frame.priority) <= {'HIGH PRIORITY', 'MEDIUM PRIORITY', 'LOW PRIORITY', 'NOT SUITABLE'} and (frame.decision == 'SELECTED').sum() == 5


@pytest.mark.parametrize('dataset_id', ADDITIONAL)
def test_profiles_declare_every_capability(dataset_id):
    assert set(PROFILES[dataset_id]['capabilities']) == set(CAPABILITIES) and set(PROFILES[dataset_id]['capabilities'].values()) <= {'SUPPORTED', 'NOT SUPPORTED'}


# Loading and schema validation
def test_ur3_real_file_loads_with_expected_shape():
    frame = ur3.load_raw()
    assert frame.shape == (7409, 24) and list(frame.columns) == ur3.EXPECTED_COLUMNS


def test_ur3_rejects_a_wrong_schema():
    with pytest.raises(ur3.SchemaError):
        ur3.validate_schema(pd.DataFrame(columns=['Num', 'other']))


def test_voraus_real_schema_has_130_signals():
    assert len(voraus.signal_columns()) == 130


def test_voraus_rejects_a_wrong_schema(tmp_path):
    path = tmp_path / 'bad.parquet'; pq.write_table(pa.table({'time': [0.0]}), path)
    with pytest.raises(voraus.SchemaError):
        voraus.signal_columns(path)


def test_kuka_parser_reads_comma_separated_values():
    assert kuka.parse_line('1.5,2.5,-3\n').tolist() == [1.5, 2.5, -3.0]


def test_kuka_rejects_a_wrong_window_length():
    with pytest.raises(kuka.SchemaError):
        kuka.window_features(np.zeros(10))


def test_aursad_real_file_has_the_documented_columns():
    import h5py
    with h5py.File(aursad.RAW_FILE, 'r') as file:
        items = {x.decode() for x in file['complete_data']['block1_items'][()]}
    assert set(aursad.SIGNALS) <= items


# Label parsing
def test_voraus_category_map_has_twelve_anomalies_and_normal():
    assert len(voraus.CATEGORY_NAMES) == 13 and voraus.CATEGORY_NAMES[12] == 'normal_operation'


def test_aursad_labels_exclude_unsupported_classes():
    assert set(aursad.LABELS) == {0, 1, 2, 3} and set(aursad.UNSUPPORTED_LABELS) == {4, 5}


def test_kuka_expected_class_counts_match_the_source():
    assert kuka.EXPECTED_WINDOWS == {'fre': 14098, 'cls': 6960, 'ctc': 7583}


def test_saved_label_counts_match_the_sources(tables):
    assert tables['additional_dataset_02'].is_anomaly.sum() == 755 and len(tables['additional_dataset_02']) == 2122
    assert tables['additional_dataset_03'].label.value_counts().to_dict() == {'free_motion': 14098, 'intentional_contact': 7583, 'accidental_collision': 6960}
    assert tables['additional_dataset_01'].grip_lost.isin([0, 1]).all() and tables['additional_dataset_01'].protective_stop.isin([0, 1]).all()


# Missing values
def test_ur3_cleaning_removes_rows_with_missing_values():
    frame = ur3.load_raw(); usable, audit = ur3.clean(frame)
    assert audit['rows_removed_missing'] == 54 and not usable[ur3.SIGNALS + ['Robot_ProtectiveStop']].isna().any().any()


def test_kuka_rejects_non_finite_windows():
    window = np.zeros(kuka.WINDOW_SAMPLES); window[3] = np.nan
    with pytest.raises(kuka.SchemaError):
        kuka.window_features(window)


@pytest.mark.parametrize('dataset_id', ADDITIONAL[1:])
def test_processed_features_have_no_missing_values(tables, dataset_id):
    table = tables[dataset_id]
    assert not table.select_dtypes('number').isna().any().any()


# Duplicate detection
def test_aursad_duplicate_rule_removes_conflicts_and_copies():
    table = pd.DataFrame({'sample': [1, 2, 3, 4, 5], 'label': ['normal', 'normal', 'normal', 'missing_screw', 'normal']})
    hashes = pd.Series(['a', 'a', 'b', 'b', 'c'], index=[1, 2, 3, 4, 5])
    kept, audit = aursad.remove_duplicate_recordings(table, hashes)
    assert kept['sample'].tolist() == [1, 5] and audit['duplicate_pairs_with_conflicting_labels'] == 1 and audit['recordings_removed_redundant_copies'] == 1


def test_aursad_saved_audit_records_duplicate_removal():
    audit = json.loads((PROCESSED / 'additional_dataset_04' / 'audit.json').read_text())
    assert audit['recordings_before_duplicate_removal'] == 2042 and audit['recordings_after_duplicate_removal'] == 1500 and audit['duplicate_pairs_with_conflicting_labels'] == 60


def test_aursad_saved_features_have_unique_recordings(tables):
    table = tables['additional_dataset_04']
    assert len(table) == 1500 and table.content_hash.is_unique


def test_kuka_saved_windows_have_unique_content(tables):
    assert tables['additional_dataset_03'].content_hash.is_unique


# Feature extraction
def test_ur3_rolling_features_never_use_future_rows():
    frame = pd.DataFrame({s: np.arange(30, dtype=float) for s in ur3.SIGNALS})
    changed = frame.copy(); changed.loc[20:, ur3.SIGNALS] = 999.0
    first, _ = ur3.extract_features(frame); second, _ = ur3.extract_features(changed)
    pd.testing.assert_frame_equal(first.iloc[:20], second.iloc[:20])


def test_kuka_features_match_hand_calculation():
    window = np.zeros(kuka.WINDOW_SAMPLES); window[0], window[1] = 3.0, -1.0
    values = dict(zip(kuka.STATS, kuka.window_features(window)))
    assert values['max'] == 3 and values['min'] == -1 and values['range'] == 4 and values['diff_peak'] == 4


def test_kuka_features_ignore_contact_position():
    rng = np.random.default_rng(0); pulse = rng.normal(size=20)
    early, late = np.zeros(kuka.WINDOW_SAMPLES), np.zeros(kuka.WINDOW_SAMPLES)
    early[100:120], late[800:820] = pulse, pulse
    assert np.allclose(kuka.window_features(early), kuka.window_features(late))


def test_kuka_feature_names_match_feature_vector_length():
    assert len(kuka.feature_names()) == len(kuka.JOINTS) * len(kuka.STATS)


def test_voraus_sample_statistics_match_hand_calculation():
    out = voraus.per_sample_statistics(np.array([1., 3., 5.]), np.array([0, 0, 1]), 's')
    assert out.loc[0, 's_mean'] == 2 and out.loc[0, 's_std'] == 1 and out.loc[1, 's_max'] == 5 and out.loc[0, 's_rms'] == pytest.approx(np.sqrt(5))


def test_aursad_summary_matches_hand_calculation():
    out = aursad.summarise(np.array([3., 4., 2.]), np.array([1, 1, 2]))
    assert out[0].tolist()[:4] == [3.5, .5, 3., 4.] and out[0][4] == pytest.approx(np.sqrt(12.5))


def test_excluded_inputs_are_not_model_features():
    names = aursad.feature_names()
    assert not [n for n in names if any(word in n for word in ('register', 'target', 'temperature', 'timestamp', 'recording_rows'))]
    assert not [n for n in ur3.extract_features(pd.DataFrame({s: [0.0, 1.0] for s in ur3.SIGNALS}))[1] if 'Temperature' in n or 'cycle' in n]


# Partition separation
def test_partition_check_rejects_shared_groups():
    with pytest.raises(PartitionError, match='more than one partition'):
        check_partitions(partition_frame(train=('a',), val=('a',)))


def test_partition_check_rejects_a_missing_partition():
    with pytest.raises(PartitionError, match='Missing partitions'):
        check_partitions(partition_frame().query("partition != 'test'"))


def test_partition_check_rejects_a_missing_class():
    frame = partition_frame(); frame = frame[~((frame.partition == 'test') & (frame.label == 1))]
    with pytest.raises(PartitionError, match='no rows for classes'):
        check_partitions(frame)


def test_ur3_partitions_are_chronological(tables):
    table = tables['additional_dataset_01']
    assert table[table.partition == 'train'].cycle.max() < table[table.partition == 'val'].cycle.min() and table[table.partition == 'val'].cycle.max() < table[table.partition == 'test'].cycle.min()


def test_kuka_blocks_stay_in_one_partition():
    blocks = kuka.assign_blocks(1000, 'cls')
    assert (blocks.groupby('group').partition.nunique() == 1).all()


def test_aursad_partitions_follow_time_within_each_class(tables):
    table = tables['additional_dataset_04']
    for _, part in table.groupby('label'):
        assert part[part.partition == 'train']['sample'].max() < part[part.partition == 'test']['sample'].min()


@pytest.mark.parametrize('dataset_id', ADDITIONAL)
def test_saved_groups_never_cross_partitions(tables, dataset_id):
    assert (tables[dataset_id].groupby('group').partition.nunique() == 1).all()


def test_voraus_training_partition_contains_only_normal_official_samples(tables):
    table = tables['additional_dataset_02']; fit = table[table.partition.isin(['train', 'val'])]
    assert not fit.is_anomaly.any() and set(fit.setting) == {voraus.OFFICIAL_TRAIN_SETTING}


def test_voraus_unseen_setting_split_holds_out_whole_settings(tables):
    pool, unsupported = voraus.held_out_setting_partitions(tables['additional_dataset_02'].drop(columns='partition'))
    assert unsupported == ['entangled', 'invalid_position', 'miss_can'] and (pool.groupby('setting').partition.nunique() == 1).all()
    check_partitions(pool, 'category_name')


# Metrics
def test_anomaly_metrics_match_hand_calculation():
    out = anomaly_scores([1, 1, 0, 0], [1, 0, 1, 0], [.9, .2, .8, .1])
    assert out['precision'] == .5 and out['recall'] == .5 and out['false_positive_rate'] == .5 and out['false_negative_rate'] == .5


def test_classification_metrics_for_perfect_prediction():
    out = classification_scores([0, 1], [0, 1], np.array([[.9, .1], [.1, .9]]), [0, 1])
    assert out['macro_f1'] == 1 and out['roc_auc'] == 1


def test_group_bootstrap_is_reproducible():
    y, p, g = np.array([0, 1] * 10), np.array([0, 1, 1, 1] * 5), np.arange(20) // 2
    assert group_bootstrap(y, p, g, [0, 1], 30) == group_bootstrap(y, p, g, [0, 1], 30)


def test_unknown_algorithm_is_refused():
    with pytest.raises(ValueError):
        make_model('Other', {})


# Registry, model loading and prediction
def test_registry_models_exist_and_match_hashes(registry):
    for dataset_id in registry.dataset_ids():
        for entry in registry.dataset(dataset_id)['supported_tasks'].values():
            assert hashlib.sha256((ROOT / entry['model_path']).read_bytes()).hexdigest() == entry['model_sha256']


def test_registry_records_required_fields(registry):
    required = {'dataset_name', 'source', 'robot_platform', 'sensor_format', 'supported_tasks', 'preprocessing_module', 'feature_schema', 'limitations'}
    for dataset_id in registry.dataset_ids():
        entry = registry.dataset(dataset_id)
        assert required <= set(entry) and all({'model_path', 'validation_method', 'metrics'} <= set(t) for t in entry['supported_tasks'].values())


def test_registry_metrics_match_saved_results(registry):
    results = pd.read_csv(ARTIFACTS / 'model_results.csv').set_index(['dataset_id', 'task'])
    for dataset_id in ADDITIONAL:
        for task, entry in registry.dataset(dataset_id)['supported_tasks'].items():
            if entry['task_type'] == 'classification':
                assert entry['metrics']['macro_f1'] == pytest.approx(results.loc[(dataset_id, task), 'test_macro_f1'])


def test_optimistic_voraus_task_is_not_served(registry):
    for (dataset_id, task) in EXCLUDED_TASKS:
        with pytest.raises(UnsupportedTaskError):
            registry.task(dataset_id, task)


def test_phase7_handover_metrics_are_preserved_in_registry(registry):
    metrics = registry.task('handover_failure_detection', 'outcome_classification')['metrics']
    assert metrics['macro_f1'] == pytest.approx(0.487, abs=5e-4) and metrics['accuracy'] == pytest.approx(0.5)


@pytest.mark.parametrize('dataset_id,task', [('additional_dataset_01', 'protective_stop'), ('additional_dataset_02', 'failure_diagnosis_unseen_settings'), ('additional_dataset_03', 'contact_classification'), ('additional_dataset_04', 'screw_failure_diagnosis')])
def test_classification_prediction_returns_a_registered_class(registry, interface, tables, dataset_id, task):
    entry = registry.task(dataset_id, task)
    result = interface.predict(dataset_id, task, observation_for(tables[dataset_id], interface._bundle(entry)['features']))
    assert result['status'] == 'COMPLETED' and result['predicted_class'] in entry['classes'] and result['limitations']


@pytest.mark.parametrize('dataset_id,task', [('additional_dataset_01', 'abnormal_state'), ('additional_dataset_02', 'anomaly_detection'), ('additional_dataset_04', 'anomaly_detection'), ('additional_dataset_05', 'official_task_1')])
def test_anomaly_prediction_returns_score_and_decision(registry, interface, tables, dataset_id, task):
    entry = registry.task(dataset_id, task)
    result = interface.predict(dataset_id, task, observation_for(tables[dataset_id], interface._bundle(entry)['features']))
    assert isinstance(result['is_anomaly'], bool) and np.isfinite(result['anomaly_score']) and result['is_anomaly'] == (result['anomaly_score'] > result['threshold'])


def test_unsupported_dataset_is_rejected(interface):
    with pytest.raises(UnsupportedDatasetError):
        interface.predict('unknown_dataset', 'task', {})


def test_unsupported_task_is_rejected(interface):
    with pytest.raises(UnsupportedTaskError):
        interface.predict('additional_dataset_03', 'anomaly_detection', {})


def test_existing_pipelines_are_not_served_by_the_feature_interface(interface):
    with pytest.raises(UnsupportedTaskError, match='unified_interface'):
        interface.predict('uci_robot_execution_failures', 'LP1', {})


@pytest.mark.parametrize('change', ['missing', 'extra', 'nan', 'text', 'bool'])
def test_invalid_observations_are_rejected(registry, interface, tables, change):
    entry = registry.task('additional_dataset_03', 'contact_classification'); features = interface._bundle(entry)['features']
    observation = observation_for(tables['additional_dataset_03'], features)
    if change == 'missing':
        observation.pop(features[0])
    elif change == 'extra':
        observation['other'] = 1.0
    else:
        observation[features[0]] = {'nan': float('nan'), 'text': 'bad', 'bool': True}[change]
    with pytest.raises(InvalidObservationError):
        interface.predict('additional_dataset_03', 'contact_classification', observation)


def test_non_dictionary_observation_is_rejected(interface):
    with pytest.raises(InvalidObservationError):
        interface.predict('additional_dataset_03', 'contact_classification', [1, 2, 3])


def test_tampered_model_is_rejected(registry, tmp_path):
    entry = registry.task('additional_dataset_01', 'grip_lost')
    copy = tmp_path / entry['model_path']; copy.parent.mkdir(parents=True); shutil.copy(ROOT / entry['model_path'], copy)
    with copy.open('ab') as handle:
        handle.write(b'0')
    with pytest.raises(ValueError, match='integrity check'):
        RegistryPredictionInterface(registry, root=tmp_path).predict('additional_dataset_01', 'grip_lost', {})


# Cross-dataset compatibility
def test_failure_transfer_experiments_are_marked_not_supported():
    table = pd.read_csv(ARTIFACTS / 'cross_dataset_experiments.csv').set_index('experiment')
    assert table.loc['Different-robot failure transfer', 'status'] == 'NOT SUPPORTED' and table.loc['Same-robot cross-dataset performance', 'status'] == 'NOT SUPPORTED'


def test_no_cross_dataset_model_was_saved():
    assert not [p.name for p in (ROOT / 'models' / 'saved' / 'phase8a').glob('*cross*')]


def test_shift_analysis_covers_six_joint_currents_from_normal_rows():
    frame = cross_dataset.load_normal_currents()
    assert set(frame.domain) == {'UR3 CobotOps', 'AURSAD UR3e'} and len(pd.read_csv(ARTIFACTS / 'cross_dataset_channel_shift.csv')) == 6


def test_domain_separability_is_group_aware_and_recorded():
    domain = json.loads((ARTIFACTS / 'cross_dataset_domain_separability.json').read_text())
    assert domain['folds'] == 5 and .5 <= domain['domain_auc_mean'] <= 1


def test_every_dataset_has_a_compatibility_profile():
    assert set(cross_dataset.PROFILES) == set(ADDITIONAL) | {'uci_robot_execution_failures', 'handover_failure_detection'}


# Earlier phases stay frozen
def test_phase7_frozen_files_are_unchanged():
    saved = pd.read_csv(ROOT / 'backups' / 'pre_phase8a_20261118' / 'phase7_frozen_sha256.csv', encoding='utf-8-sig')
    assert len(saved) == 29
    for row in saved.itertuples():
        assert hashlib.sha256((ROOT / row.path).read_bytes()).hexdigest().upper() == row.sha256
