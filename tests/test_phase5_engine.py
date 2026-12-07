import ast
import hashlib

import joblib
import numpy as np
import pandas as pd
import pytest

from feature_engineering.corrected_features import extract_features
from health_monitoring import RobotHealthEngine, format_report
from health_monitoring.prediction_engine import InputValidationError, parse_sensor_values
from preprocessing.phase5_dataset import NORMAL_LABEL, RAW_DIR, ROOT, TASKS, load_task
from preprocessing.uci_loader import load_all_uci

TASK_LIST = list(TASKS)
BACKUP = ROOT / 'backups' / 'pre_phase5_20261118'


@pytest.fixture(scope='module')
def engine():
    return RobotHealthEngine()


@pytest.mark.parametrize('task', TASK_LIST)
def test_dataset_loading_matches_raw_files(task):
    raw = load_all_uci(str(RAW_DIR))[task]
    data = load_task(task)
    positions = [raw['record_ids'].index(r) for r in data.record_ids]
    assert np.array_equal(data.matrices, raw['matrices'][positions])
    assert data.labels.tolist() == [raw['labels'][p] for p in positions]


def test_raw_uci_files_are_unchanged():
    manifest = pd.read_csv(BACKUP / 'raw_data_sha256_manifest.csv', encoding='utf-8-sig')
    small = manifest[manifest.relative_path.str.startswith(('data\\raw', 'robot+execution+failures\\'))]
    assert len(small) == 20
    for row in small.itertuples():
        assert hashlib.sha256((ROOT / row.relative_path.replace('\\', '/')).read_bytes()).hexdigest().upper() == row.sha256


@pytest.mark.parametrize('task', TASK_LIST)
def test_model_bundle_loads_and_predicts_known_classes(task):
    bundle = joblib.load(ROOT / 'models' / 'saved' / 'phase5' / f'{task.lower()}_final_bundle.joblib')
    data = load_task(task)
    predictions = bundle['pipeline'].predict(extract_features(data.matrices[:5], bundle['representation']))
    assert set(predictions) <= set(data.classes) and bundle['classes'] == data.classes
    assert len(bundle['feature_names']) == extract_features(data.matrices[:1], bundle['representation']).shape[1]


@pytest.mark.parametrize('task', TASK_LIST)
def test_report_contains_every_required_output(engine, task):
    data = load_task(task)
    report = engine.assess(task, data.matrices[0], {'robot': 'test'})
    assert report.data_validation_status == 'VALID' and report.error is None
    assert report.execution_status in {'NORMAL', 'ABNORMAL', 'REVIEW REQUIRED'}
    assert report.predicted_failure_category in data.classes
    assert 0 <= report.prediction_confidence <= 1 and 0 <= report.validated_class_recall <= 1
    assert np.isfinite(report.anomaly_score) and report.anomaly_status in {'ANOMALOUS', 'WITHIN NORMAL THRESHOLD'}
    assert report.abnormality_severity_index >= 0 and 0 <= report.severity_reference_percentile <= 100
    assert report.important_features and report.model_identifier.startswith(task)
    assert report.robot_metadata == {'robot': 'test'}


def test_status_follows_classifier_and_detector_agreement(engine):
    data = load_task('LP4')
    for matrix in data.matrices[::10]:
        r = engine.assess('LP4', matrix)
        abnormal = r.predicted_failure_category != NORMAL_LABEL['LP4']
        flagged = r.anomaly_status == 'ANOMALOUS'
        expected = 'ABNORMAL' if abnormal and flagged else 'NORMAL' if not abnormal and not flagged else 'REVIEW REQUIRED'
        assert r.execution_status == expected


def test_flat_and_matrix_inputs_give_identical_results(engine):
    m = load_task('LP1').matrices[20]
    a, b = engine.assess('LP1', m.tolist()), engine.assess('LP1', m.reshape(90).tolist())
    assert a.to_dict() == b.to_dict()


def test_engine_is_reproducible_across_instances():
    m = load_task('LP5').matrices[60]
    assert RobotHealthEngine().assess('LP5', m).to_dict() == RobotHealthEngine().assess('LP5', m).to_dict()


def test_lowercase_task_is_accepted(engine):
    assert engine.assess(' lp1 ', load_task('LP1').matrices[0]).task == 'LP1'


@pytest.mark.parametrize('values', [np.zeros(89), np.zeros((15, 5)), np.zeros((6, 15)), [], [[1, 2], [3]]])
def test_invalid_dimensions_are_rejected_without_prediction(engine, values):
    r = engine.assess('LP1', values if isinstance(values, list) else values.tolist())
    assert r.data_validation_status == 'REJECTED' and r.predicted_failure_category is None and r.anomaly_score is None


@pytest.mark.parametrize('bad', [None, float('nan'), float('inf'), 'abc', True])
def test_missing_or_invalid_values_are_rejected(engine, bad):
    values = np.zeros(90).tolist(); values[10] = bad
    r = engine.assess('LP1', values)
    assert r.data_validation_status == 'REJECTED' and r.error and r.predicted_failure_category is None


def test_missing_sensor_payload_is_rejected(engine):
    assert engine.assess('LP1', None).data_validation_status == 'REJECTED'


@pytest.mark.parametrize('task', ['LP9', '', None, 3])
def test_unknown_task_is_rejected(engine, task):
    r = engine.assess(task, np.zeros(90).tolist())
    assert r.data_validation_status == 'REJECTED' and 'Unknown LP task' in r.error


def test_unsupported_failure_category_is_rejected(engine):
    r = engine.assess('LP1', np.zeros(90).tolist(), {'expected_failure_category': 'gear_wear'})
    assert r.data_validation_status == 'REJECTED' and 'Unsupported failure category' in r.error


def test_invalid_metadata_is_rejected(engine):
    assert engine.assess('LP1', np.zeros(90).tolist(), 'robot-a').data_validation_status == 'REJECTED'


def test_out_of_range_input_is_scored_with_a_warning(engine):
    r = engine.assess('LP1', np.full(90, 99999.0).tolist())
    assert r.data_validation_status == 'VALID WITH WARNINGS' and r.warnings


def test_parse_rejects_wrong_shape_with_clear_message():
    with pytest.raises(InputValidationError, match='Expected 90 values'):
        parse_sensor_values(np.zeros(10).tolist())


def test_text_report_avoids_unsupported_claims(engine):
    text = format_report(engine.assess('LP1', load_task('LP1').matrices[30]))
    assert 'ROBOT HEALTH MONITOR' in text and 'does not predict future failures' in text
    assert 'Experimental Abnormality Severity Index' in text


def test_rejected_report_renders_the_error(engine):
    assert 'Error:' in format_report(engine.assess('LP9', []))


@pytest.mark.parametrize('module', ['models/final_model_selection.py', 'evaluation/nested_cross_validation.py', 'anomaly_detection/validated_anomaly.py'])
def test_training_code_never_references_handover_archives(module):
    tree = ast.parse((ROOT / module).read_text(encoding='utf-8'))
    strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    assert not [s for s in strings if 'val_set' in s or 'test_set' in s or 'handover' in s.lower()]


def test_handover_inventory_records_the_missing_training_archive():
    # This inventory is the saved Phase 5 snapshot, taken before the training archive was downloaded in Phase 7.
    inventory = pd.read_csv(ROOT / 'reports' / 'phase5_artifacts' / 'handover_split_inventory.csv').set_index('split')
    assert inventory.loc['training', 'label_files'] == 337 and inventory.loc['training', 'labels_with_sensor_files'] == 2
    assert inventory.loc['training', 'labels_missing_sensor_files'] == 335
    assert inventory.loc['val', 'labels_missing_sensor_files'] == 0 and inventory.loc['test', 'labels_missing_sensor_files'] == 0
