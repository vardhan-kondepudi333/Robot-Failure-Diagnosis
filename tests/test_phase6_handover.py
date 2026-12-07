import hashlib
import io
import json
import tarfile

import numpy as np
import pandas as pd
import pytest

from handover.archive_validator import (STATUS_COMPLETE, STATUS_CORRUPT, STATUS_INCOMPLETE, STATUS_MISSING, assess_training_archive,
                                        scan_sensor_archive)
from handover.data_integrity import DATASHEET_TABLE_I, find_duplicate_recordings
from handover.dataset_loader import (BLOCKED_MESSAGE, HandoverDataset, PartitionAccessError, TrainingDataMissingError,
                                     assert_partitions_disjoint, match_labels_to_sensors, require_training_data)
from handover.feature_extraction import (HandoverInputError, extract_features, feature_names, resample_uniform, validate_recording)
from handover.label_parser import LabelError, LabelRecord, global_key, load_partition_labels, parse_label
from handover.sensor_parser import REQUIRED_STREAMS, SensorFormatError, check_trial, parse_npy_bytes, read_npy_header, timestamp_issues
from health_monitoring.unified_interface import DATASET_HANDOVER, DATASET_UCI, UnifiedHealthInterface
from preprocessing.phase5_dataset import ROOT, load_task

ARTIFACTS = ROOT / 'reports' / 'phase6_artifacts'
VALID_LABEL = {'robot': 'Toyota HSR', 'task': 'robot to human handover', 'outcome': 2}


def npy(array):
    buffer = io.BytesIO(); np.save(buffer, array); return buffer.getvalue()


def trial_files(seed=0, m=5, p=20, n=12, k=3, training=True):
    rng = np.random.default_rng(seed)
    files = {
        'head_cam.mp4': b'video', 'head_cam_ts.npy': npy(np.linspace(0, 2, m)), 'human_activity.npy': npy(np.zeros(m, dtype=int)),
        'robot_actions.npy': npy(np.zeros(m, dtype=int)), 'i3d_kinetics_flow.npy': npy(np.zeros((m - 1, 1024), dtype=np.float32)),
        'i3d_kinetics_rgb.npy': npy(np.zeros((m, 1024), dtype=np.float32)), 'joint_efforts.npy': npy(rng.normal(size=(n, k))),
        'joint_names.npy': npy(np.array(['a', 'b', 'c'])), 'joint_pos_resampled.npy': npy(rng.normal(size=(m, k))),
        'joint_positions.npy': npy(rng.normal(size=(n, k))), 'joint_state_ts.npy': npy(np.linspace(0, 2, n)),
        'joint_velocities.npy': npy(rng.normal(size=(n, k))), 'task_info.json': json.dumps({'robot': 'Toyota HSR', 'task': 'robot to human handover'}).encode(),
        'wrench.npy': npy(rng.normal(size=(p, 6))), 'wrench_resampled.npy': npy(rng.normal(size=(m, 6))), 'wrench_ts.npy': npy(np.linspace(0, 2, p)),
    }
    if training:
        files['i3d_kinetics_rgb_augmented.npy'] = npy(np.zeros((m, 5, 1024), dtype=np.float32))
    return files


def write_archive(path, trials, top='training_set'):
    with tarfile.open(path, 'w:gz') as tar:
        for trial, files in trials.items():
            for name, data in files.items():
                info = tarfile.TarInfo(f'{top}/{trial}/{name}'); info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return path


def write_labels(root, partition, trials):
    with tarfile.open(root / f'{partition}_labels.tar.gz', 'w:gz') as tar:
        for trial in trials:
            data = json.dumps(VALID_LABEL).encode(); info = tarfile.TarInfo(f'labels/{trial}.json'); info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def uniform_recording(func, seconds=4.0, rate=100.0):
    t = np.arange(0, seconds + 1e-9, 1 / rate); w = np.zeros((t.size, 6)); w[:, 0] = func(t)
    return w, t


def feature(w, t, name):
    return extract_features(w, t)[feature_names().index(name)]


# Label parsing
def test_valid_label_is_parsed():
    record = parse_label('training', 'trial0001', VALID_LABEL)
    assert record.key == 'training/trial0001' and record.outcome_name == 'no grasp'


def test_outcome_names_depend_on_handover_task():
    assert parse_label('val', 'trial0001', {**VALID_LABEL, 'task': 'human to robot handover'}).outcome_name == 'no release'


@pytest.mark.parametrize('change', [{'robot': 'Unknown'}, {'task': 'other'}, {'outcome': 4}, {'outcome': -1}, {'outcome': '1'}, {'outcome': True}])
def test_invalid_label_values_are_rejected(change):
    with pytest.raises(LabelError):
        parse_label('training', 'trial0001', {**VALID_LABEL, **change})


def test_missing_label_field_is_rejected():
    with pytest.raises(LabelError, match='missing label fields'):
        parse_label('training', 'trial0001', {'robot': 'Toyota HSR'})


@pytest.mark.parametrize('partition,trial', [('train', 'trial0001'), ('val', 'run1')])
def test_invalid_global_keys_are_rejected(partition, trial):
    with pytest.raises(LabelError):
        global_key(partition, trial)


def test_duplicate_label_files_are_detected(tmp_path):
    write_labels(tmp_path, 'val', ['trial0001', 'trial0001'])
    with pytest.raises(LabelError, match='duplicate label files'):
        load_partition_labels(tmp_path, 'val')


def test_real_label_counts_match_the_dataset():
    dataset = HandoverDataset(ROOT)
    assert {p: len(dataset.labels[p]) for p in dataset.labels} == {'training': 337, 'val': 101, 'test': 151}


def test_real_labels_match_datasheet_table():
    check = pd.read_csv(ARTIFACTS / 'handover_datasheet_table_check.csv')
    assert len(check) == 4 * len(DATASHEET_TABLE_I) and check['match'].all() and check.label_files.sum() == 589


# Sensor parsing
def test_npy_header_is_read_without_loading_data():
    shape, dtype, header = read_npy_header(io.BytesIO(npy(np.zeros((4, 6)))))
    assert shape == (4, 6) and dtype == np.float64 and header > 0


@pytest.mark.parametrize('parser', [lambda b: read_npy_header(io.BytesIO(b)), parse_npy_bytes])
def test_corrupted_npy_is_rejected(parser):
    with pytest.raises(SensorFormatError):
        parser(b'not a numpy file')


def test_pickled_npy_is_refused():
    buffer = io.BytesIO(); np.save(buffer, np.array([{'a': 1}], dtype=object), allow_pickle=True)
    with pytest.raises(SensorFormatError):
        parse_npy_bytes(buffer.getvalue())


def test_backward_timestamps_are_errors():
    assert timestamp_issues('ts', np.array([0., 1., .5]))[0]


def test_repeated_timestamps_are_warnings():
    errors, warnings = timestamp_issues('ts', np.array([0., 1., 1., 1.2]))
    assert not errors and warnings


def test_dimension_mismatch_is_reported():
    errors, _ = check_trial({'wrench_ts.npy': (10,), 'wrench.npy': (9, 6)}, {})
    assert any('wrench.npy' in e for e in errors)


def test_missing_measurements_are_reported():
    errors, _ = check_trial({}, {'wrench.npy': np.array([[np.nan] * 6, [0.] * 6])})
    assert any('non-finite' in e for e in errors)


def test_flatlined_wrench_is_an_error():
    errors, _ = check_trial({}, {'wrench.npy': np.ones((10, 6))})
    assert any('no usable signal' in e for e in errors)


def test_single_constant_channel_is_only_a_warning():
    w = np.random.default_rng(0).normal(size=(10, 6)); w[:, 2] = 1
    errors, warnings = check_trial({}, {'wrench.npy': w})
    assert not errors and any('constant channels [2]' in x for x in warnings)


def test_saved_flatlined_recordings_are_not_counted_as_valid():
    trials = pd.read_csv(ARTIFACTS / 'handover_trial_integrity.csv', keep_default_na=False)
    flat = trials[trials.errors.str.contains('no usable signal')]
    assert len(flat) == 14 and not flat.valid_sensor_record.any()


def test_invalid_activity_class_is_reported():
    errors, _ = check_trial({}, {'human_activity.npy': np.array([0, 7])})
    assert any('class IDs' in e for e in errors)


# Archive validation
def test_valid_archive_scans_clean(tmp_path):
    scan = scan_sensor_archive(write_archive(tmp_path / 'a.tar.gz', {'trial0001': trial_files()}), 'training')
    assert scan.status == STATUS_COMPLETE and scan.trials['trial0001'].valid and scan.trials['trial0001'].wrench_sha256


def test_missing_stream_is_detected(tmp_path):
    files = trial_files(); files.pop('wrench.npy')
    scan = scan_sensor_archive(write_archive(tmp_path / 'a.tar.gz', {'trial0001': files}), 'training')
    assert any('missing stream wrench.npy' in e for e in scan.trials['trial0001'].errors)


def test_training_only_stream_is_required_for_training(tmp_path):
    path = write_archive(tmp_path / 'a.tar.gz', {'trial0001': trial_files(training=False)})
    assert not scan_sensor_archive(path, 'training').trials['trial0001'].valid
    assert scan_sensor_archive(path, 'val').trials['trial0001'].valid


def test_truncated_archive_is_reported_as_corrupt(tmp_path):
    path = write_archive(tmp_path / 'a.tar.gz', {'trial0001': trial_files()})
    path.write_bytes(path.read_bytes()[:len(path.read_bytes()) // 2])
    assert scan_sensor_archive(path, 'training').status == STATUS_CORRUPT


def test_missing_archive_is_reported(tmp_path):
    assert scan_sensor_archive(tmp_path / 'absent.tar.gz', 'val').status == STATUS_MISSING


def test_missing_training_archive_assessment(tmp_path):
    result = assess_training_archive(tmp_path, ['trial0001', 'trial0002'])
    assert result['status'] == STATUS_MISSING and result['missing_trials'] == ['trial0001', 'trial0002'] and result['valid_trials'] == 0


def test_partial_training_archive_is_incomplete(tmp_path):
    write_archive(tmp_path / 'training_set.tar.gz', {'trial0001': trial_files()})
    result = assess_training_archive(tmp_path, ['trial0001', 'trial0002'])
    assert result['status'] == STATUS_INCOMPLETE and result['missing_trials'] == ['trial0002']


def test_complete_training_archive_is_accepted(tmp_path):
    write_archive(tmp_path / 'training_set.tar.gz', {'trial0001': trial_files(1), 'trial0002': trial_files(2)})
    assert assess_training_archive(tmp_path, ['trial0001', 'trial0002'])['status'] == STATUS_COMPLETE


def test_training_is_blocked_when_the_archive_is_missing(tmp_path):
    for partition, trials in (('training', ['trial0001']), ('val', ['trial0002']), ('test', ['trial0003'])):
        write_labels(tmp_path, partition, trials)
    with pytest.raises(TrainingDataMissingError, match=BLOCKED_MESSAGE):
        require_training_data(tmp_path)


# Matching, duplicates and partition separation
def test_trial_matching_finds_missing_recordings_and_labels():
    matches = {m.trial: m for m in match_labels_to_sensors('val', ['trial0001', 'trial0002'], ['trial0002', 'trial0003'])}
    assert not matches['trial0001'].has_sensors and not matches['trial0003'].has_label
    assert matches['trial0002'].has_label and matches['trial0002'].has_sensors


def test_duplicate_recordings_are_detected_across_partitions():
    rows = pd.DataFrame({'key': ['val/trial0001', 'test/trial0009', 'test/trial0002'], 'partition': ['val', 'test', 'test'],
                         'trial': ['trial0001', 'trial0009', 'trial0002'], 'wrench_sha256': ['same', 'same', 'other']})
    assert set(find_duplicate_recordings(rows).key) == {'val/trial0001', 'test/trial0009'}


def test_reused_trial_numbers_get_distinct_keys():
    assert global_key('training', 'trial0042') != global_key('val', 'trial0042')
    assert_partitions_disjoint({'training': ['training/trial0042'], 'val': ['val/trial0042']})


def test_key_under_wrong_partition_is_rejected():
    with pytest.raises(ValueError):
        assert_partitions_disjoint({'training': ['val/trial0042']})


def test_dataset_has_no_method_that_merges_partitions():
    assert not [n for n in dir(HandoverDataset) if any(w in n.lower() for w in ('merge', 'combine', 'concat', 'all_trials'))]


@pytest.mark.parametrize('partition', ['val', 'test'])
def test_held_out_access_requires_a_permitted_purpose(partition):
    with pytest.raises(PartitionAccessError):
        HandoverDataset(ROOT).load_held_out_trial(partition, 'trial0001', purpose='training')


def test_saved_integrity_keys_are_globally_unique():
    trials = pd.read_csv(ARTIFACTS / 'handover_trial_integrity.csv')
    assert trials.key.is_unique and len(trials) == 589


def test_saved_integrity_counts_agree_with_trial_rows():
    trials = pd.read_csv(ARTIFACTS / 'handover_trial_integrity.csv')
    summary = pd.read_csv(ARTIFACTS / 'handover_integrity_summary.csv').set_index('partition')
    for partition, part in trials.groupby('partition'):
        assert summary.loc[partition, 'valid_sensor_records'] == part.valid_sensor_record.sum()
    assert summary.loc['training', 'labels_without_sensors'] == 0 and summary.loc['training', 'sensor_archive'] == 'training_set.tar.gz'


# Feature extraction
def test_feature_dimension_and_names():
    w, t = uniform_recording(np.sin)
    names = feature_names()
    assert extract_features(w, t).shape == (len(names),) and len(names) == len(set(names)) == 138


def test_sine_statistics_match_theory():
    w, t = uniform_recording(lambda x: 3 * np.sin(2 * np.pi * 2 * x + .3))
    assert feature(w, t, 'Fx_rms') == pytest.approx(3 / np.sqrt(2), rel=5e-3)
    assert feature(w, t, 'Fx_peak_abs') == pytest.approx(3, rel=1e-2)
    assert feature(w, t, 'Fx_zero_crossing_rate') == pytest.approx(4, rel=.05)
    assert feature(w, t, 'Fx_integrated_square') == pytest.approx(4.5 * 4, rel=1e-2)


def test_ramp_slope_uses_seconds():
    w, t = uniform_recording(lambda x: 2.5 * x + 1)
    assert feature(w, t, 'Fx_slope') == pytest.approx(2.5) and feature(w, t, 'Fx_total_variation_rate') == pytest.approx(2.5)


def test_mean_crossing_ignores_a_constant_offset():
    w, t = uniform_recording(lambda x: 10 + np.sin(2 * np.pi * x + .3))
    assert feature(w, t, 'Fx_zero_crossing_rate') == 0 and feature(w, t, 'Fx_mean_crossing_rate') == pytest.approx(2, rel=.05)


def test_force_and_torque_magnitudes():
    t = np.arange(0, 2, .01); w = np.tile([3., 4., 12., 2., 3., 6.], (t.size, 1))
    assert feature(w, t, 'F_magnitude_mean') == pytest.approx(13) and feature(w, t, 'T_magnitude_mean') == pytest.approx(7)


def test_time_windows_separate_early_and_late_signal():
    w, t = uniform_recording(lambda x: (x > 3).astype(float) * 5)
    assert feature(w, t, 'Fx_early_mean') == 0 and feature(w, t, 'Fx_late_mean') > 3


def test_irregular_sampling_gives_time_correct_features():
    t = np.sort(np.random.default_rng(0).uniform(0, 4, 800)); t[0], t[-1] = 0, 4
    w = np.zeros((t.size, 6)); w[:, 0] = 2 * t
    assert feature(w, t, 'Fx_slope') == pytest.approx(2, rel=1e-6)


def test_repeated_timestamps_are_handled():
    t = np.array([0., 0., 1., 2.]); w = np.arange(24, dtype=float).reshape(4, 6)
    assert np.isfinite(resample_uniform(w, t)).all()


@pytest.mark.parametrize('wrench,timestamps', [(np.zeros((10, 5)), np.linspace(0, 2, 10)), (np.zeros((10, 6)), np.linspace(0, 2, 9)),
                                               (np.zeros((10, 6)), np.linspace(2, 0, 10)), (np.zeros((10, 6)), np.linspace(0, .1, 10)),
                                               (np.full((10, 6), np.nan), np.linspace(0, 2, 10)), ('bad', 'input')])
def test_invalid_recordings_are_rejected(wrench, timestamps):
    with pytest.raises(HandoverInputError):
        validate_recording(wrench, timestamps)


def test_feature_names_do_not_claim_physical_units_or_energy():
    assert not [n for n in feature_names() if any(w in n.lower() for w in ('energy', 'newton', 'joule', 'impulse', '_nm'))]


def test_sample_trial_features_were_independently_verified():
    check = pd.read_csv(ARTIFACTS / 'handover_feature_verification.csv')
    assert len(check) == 60 and check['match'].all()


# Unified interface
@pytest.fixture(scope='module')
def interface():
    return UnifiedHealthInterface()


def handover_observation():
    w, t = uniform_recording(np.sin)
    return {'wrench': w.tolist(), 'timestamps': t.tolist()}


def test_uci_prediction_matches_existing_engine(interface):
    matrix = load_task('LP1').matrices[30]
    result = interface.predict(DATASET_UCI, 'LP1', matrix)
    report = interface.uci_engine.assess('LP1', matrix)
    assert result.prediction_status == 'COMPLETED' and result.predicted_failure_category == report.predicted_failure_category
    assert result.prediction_confidence == report.prediction_confidence and result.anomaly_score == report.anomaly_score
    assert result.experimental_abnormality_severity == report.abnormality_severity_index and result.important_sensor_features
    assert result.model_identifier == report.model_identifier and result.dataset_version


def test_uci_accepts_the_correct_model_identifier(interface):
    matrix = load_task('LP1').matrices[30]
    model = interface.uci_engine.assess('LP1', matrix).model_identifier
    assert interface.predict(DATASET_UCI, 'LP1', matrix, model_id=model).prediction_status == 'COMPLETED'


def test_uci_rejects_an_unknown_model_identifier(interface):
    result = interface.predict(DATASET_UCI, 'LP1', load_task('LP1').matrices[0], model_id='other')
    assert result.prediction_status == 'REJECTED' and result.predicted_failure_category is None


def test_uci_rejects_invalid_input_and_unknown_task(interface):
    assert interface.predict(DATASET_UCI, 'LP1', [1, 2]).input_validation_status == 'REJECTED'
    assert interface.predict(DATASET_UCI, 'LP9', np.zeros(90).tolist()).prediction_status == 'REJECTED'


def test_uci_rejects_an_unsupported_platform(interface):
    result = interface.predict(DATASET_UCI, 'LP1', np.zeros(90).tolist(), robot_platform='Toyota HSR')
    assert result.prediction_status == 'REJECTED' and 'Unsupported robot platform' in result.message


@pytest.mark.parametrize('dataset', ['OTHER', None, 3])
def test_unsupported_dataset_is_rejected(interface, dataset):
    result = interface.predict(dataset, 'LP1', [])
    assert result.prediction_status == 'REJECTED' and 'Unsupported dataset' in result.message


def test_handover_valid_input_returns_blocked_without_a_frozen_model(interface, tmp_path):
    without_model = UnifiedHealthInterface(interface.uci_engine, handover_model_dir=tmp_path)
    result = without_model.predict(DATASET_HANDOVER, 'R2H', handover_observation(), robot_platform='Kinova Gen3')
    assert result.input_validation_status == 'VALID' and result.prediction_status == 'BLOCKED' and BLOCKED_MESSAGE in result.message
    assert result.predicted_failure_category is None and result.prediction_confidence is None and result.anomaly_score is None
    assert result.model_identifier is None


@pytest.mark.parametrize('platform', ['UR5', None])
def test_handover_rejects_unsupported_platform(interface, platform):
    result = interface.predict(DATASET_HANDOVER, 'R2H', handover_observation(), robot_platform=platform)
    assert result.prediction_status == 'REJECTED' and 'Unsupported robot platform' in result.message


def test_handover_rejects_flatlined_recording(interface):
    t = np.arange(0, 2, .01)
    result = interface.predict(DATASET_HANDOVER, 'R2H', {'wrench': np.ones((t.size, 6)), 'timestamps': t}, robot_platform='Toyota HSR')
    assert result.input_validation_status == 'REJECTED' and 'no usable signal' in result.message


def test_handover_rejects_unknown_task(interface):
    assert 'Unsupported Handover task' in interface.predict(DATASET_HANDOVER, 'LP1', handover_observation(), robot_platform='Toyota HSR').message


@pytest.mark.parametrize('observation', [None, {'wrench': []}, {'wrench': [[1, 2]], 'timestamps': [0]}])
def test_handover_rejects_invalid_observation(interface, observation):
    assert interface.predict(DATASET_HANDOVER, 'H2R', observation, robot_platform='Toyota HSR').input_validation_status == 'REJECTED'


def test_required_streams_cover_the_wrench_files():
    assert {'wrench.npy', 'wrench_ts.npy', 'task_info.json'} <= set(REQUIRED_STREAMS)


def test_phase5_reports_were_not_modified():
    saved = pd.read_csv(ROOT / 'backups' / 'pre_phase6_20261118' / 'phase5_reports_sha256.csv', encoding='utf-8-sig')
    for row in saved.itertuples():
        assert hashlib.sha256((ROOT / 'reports' / row.name).read_bytes()).hexdigest().upper() == row.sha256
