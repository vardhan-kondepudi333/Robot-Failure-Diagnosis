import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from additional_datasets import me_ad
from additional_datasets.evaluation import ARTIFACTS, PROCESSED, ROOT, check_partitions
from health_monitoring.registry_interface import DatasetRegistry, UnsupportedTaskError


def recording(rows=200):
    values = np.zeros((rows, me_ad.CSV_COLUMNS)); values[:, 18:24] = 1.0
    return values


def csv_bytes(values):
    buffer = io.StringIO(); pd.DataFrame(values).to_csv(buffer, header=False, index=False); return buffer.getvalue().encode()


@pytest.fixture(scope='module')
def saved():
    return pd.read_parquet(PROCESSED / me_ad.DATASET_ID / 'features.parquet')


@pytest.fixture(scope='module')
def audit():
    return json.loads((PROCESSED / me_ad.DATASET_ID / 'audit.json').read_text())


# Safe loading and schema
def test_pipeline_source_never_loads_pickles_or_runs_archive_scripts():
    source = (ROOT / 'additional_datasets' / 'me_ad.py').read_text(encoding='utf-8')
    assert not [word for word in ('import pickle', 'read_pickle', 'pickle.load', 'exec(', 'subprocess', 'os.system', 'extractall') if word in source]


def test_only_raw_csv_members_are_listed(tmp_path):
    path = tmp_path / 'a.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        for name in ('ME-AD/CSV/1050_CSV/b.csv', 'ME-AD/CSV/1050_CSV/a.csv', 'ME-AD/Pandas/1050/cleaned_dataset_0.pkl', 'ME-AD/Import_data.py'):
            archive.writestr(name, 'x')
    with zipfile.ZipFile(path) as archive:
        assert me_ad.list_recordings(archive) == {'1050': ['ME-AD/CSV/1050_CSV/a.csv', 'ME-AD/CSV/1050_CSV/b.csv']}


def test_csv_parser_accepts_the_real_column_count():
    assert me_ad.parse_csv(csv_bytes(recording(3))).shape == (3, 36)


def test_csv_parser_rejects_the_wrong_column_count():
    with pytest.raises(me_ad.SchemaError):
        me_ad.parse_csv(csv_bytes(np.zeros((3, 24))))


def test_real_archive_has_all_documented_operations(audit):
    assert audit['csv_recordings'] == 28824 and audit['operations'] == 16 and audit['pickle_files_loaded'] == 0 and audit['scripts_executed'] == 0


# Cleaning
def test_cleaning_trims_recording_edges():
    tau, _, _, info = me_ad.clean_recording(recording(200))
    assert len(tau) == 200 - 4 - 2 * me_ad.TRIM_SAMPLES and info['corrupted_samples'] == 0


def test_cleaning_removes_a_window_around_read_errors():
    values = recording(400); values[200, 12] = me_ad.ACC_THRESHOLD + 1
    tau, _, _, info = me_ad.clean_recording(values)
    assert info['corrupted_samples'] == 1 and len(tau) == 400 - 4 - 2 * me_ad.TRIM_SAMPLES - (2 * me_ad.SAFETY_WINDOW - 1)


def test_cleaning_counts_missing_rows():
    values = recording(300); values[100, 20] = np.nan
    tau, _, _, info = me_ad.clean_recording(values)
    assert info['missing_rows'] == 1 and np.isfinite(tau).all()


def test_cleaning_rejects_a_recording_with_no_usable_samples():
    with pytest.raises(me_ad.SchemaError):
        me_ad.clean_recording(recording(40))


def test_motor_direction_matches_the_source_convention():
    tau, _, _, _ = me_ad.clean_recording(recording(200))
    assert tau[0].tolist() == me_ad.MOTOR_DIRECTION.tolist()


# Features
def test_feature_names_cover_every_joint_equally():
    names = me_ad.feature_names()
    assert len(names) == 48 and all(sum(n.startswith(f'joint{j}_') for n in names) == 8 for j in range(1, 7))


def test_features_match_hand_calculation():
    tau, dq, ddq = np.tile([[3.], [-1.]], (1, 6)), np.tile([[2.], [-2.]], (1, 6)), np.tile([[0.], [4.]], (1, 6))
    values = dict(zip(me_ad.STATS, me_ad.extract_features(tau, dq, ddq)[:8]))
    assert values['tau_mean'] == 1 and values['tau_max'] == 3 and values['tau_min'] == -1 and values['tau_sign_dq_mean'] == 2 and values['dq_rms'] == 2
    assert values['tau_rms'] == pytest.approx(np.sqrt(5)) and values['ddq_rms'] == pytest.approx(np.sqrt(8))


# Task definition and partitions
def test_tasks_match_the_dataset_readme():
    assert me_ad.TASKS[2] == (me_ad.FAMILY_105, me_ad.FAMILY_110) and me_ad.TASKS[4] == (me_ad.FAMILY_3, me_ad.FAMILY_2) and len(me_ad.TASKS) == 7


def test_cycle_ranges_do_not_overlap_and_stay_within_healthy_cycles():
    ranges = [set(me_ad.TRAIN_CYCLES), set(me_ad.VAL_CYCLES), set(me_ad.HEALTHY_TEST_CYCLES)]
    assert not (ranges[0] & ranges[1] or ranges[0] & ranges[2] or ranges[1] & ranges[2]) and max(me_ad.HEALTHY_TEST_CYCLES) == 69


@pytest.mark.parametrize('task', [f'official_task_{i}' for i in range(1, 8)])
def test_saved_task_partitions_are_separate_and_correctly_sized(saved, task):
    table = saved[saved.task == task]
    check_partitions(table, None)
    assert table.groupby('partition').size().to_dict() == {'test': 90, 'train': 20, 'val': 10} and table[table.partition != 'test'].is_anomaly.sum() == 0 and table.is_anomaly.sum() == 50


def test_unlabelled_intermediate_cycles_are_never_used_for_evaluation(saved):
    positions = saved.cycle_position
    assert ((positions < 70) & (positions >= -50)).all()


def test_labels_follow_the_readme_rule(saved):
    assert saved.loc[saved.is_anomaly, 'cycle_position'].lt(0).all() and saved.loc[~saved.is_anomaly, 'cycle_position'].between(0, 69).all()


def test_degradation_trend_uses_only_unlabelled_cycles():
    trend = pd.read_csv(ARTIFACTS / 'me_ad_degradation_trend.csv')
    assert trend.cycle_position.min() >= 70 and len(trend) > 10


# Results, controls and registry
def test_all_detectors_are_reported_for_all_tasks():
    table = pd.read_csv(ARTIFACTS / 'anomaly_results.csv'); table = table[table.dataset_id == me_ad.DATASET_ID]
    assert len(table) == 21 and table.saved_primary_model.sum() == 7 and set(table[table.saved_primary_model].detector) == {'Isolation_Forest'}


def test_control_results_cover_every_task_and_joint():
    table = pd.read_csv(ARTIFACTS / 'me_ad_diagnostics.csv')
    assert len(table) == 7 and {f'joint{j}_roc_auc' for j in range(1, 7)} | {'healthy_drift_control_auc'} <= set(table.columns)


def test_registry_serves_only_in_distribution_tasks():
    assert sorted(DatasetRegistry().dataset(me_ad.DATASET_ID)['supported_tasks']) == ['official_task_1', 'official_task_3', 'official_task_7']


@pytest.mark.parametrize('task', [2, 4, 5, 6])
def test_registry_refuses_unreliable_unseen_operation_tasks(task):
    with pytest.raises(UnsupportedTaskError):
        DatasetRegistry().task(me_ad.DATASET_ID, f'official_task_{task}')


def test_registry_declares_unsupported_experiments():
    missing = DatasetRegistry().dataset(me_ad.DATASET_ID)['not_supported']
    assert {'severity_assessment', 'multiclass_failure_diagnosis', 'cross_platform_generalisation'} <= set(missing)
