import hashlib
import json
import shutil

import joblib
import numpy as np
import pandas as pd
import pytest

from handover.archive_validator import STATUS_COMPLETE, STATUS_INCOMPLETE, STATUS_USABLE, assess_training_archive
from handover.dataset_loader import PartitionAccessError, TrainingDataMissingError, require_training_data, sensor_archive_name
from handover.feature_extraction import feature_names
from handover.feature_store import FROZEN_MANIFEST, check_access, extract_partition, iter_wrench_recordings
from handover.final_evaluation import MAIN, build_predictions, load_frozen_bundle, paired_difference
from handover.model_pipeline import (CLASS_NAMES, MODEL_FEATURES, BaselineModel, Candidate, HandoverOutcomeModel, WrenchPreprocessor, bootstrap_intervals,
                                     candidate_grid, classification_metrics, confusion_table, per_class_table)
from handover.model_training import ARTIFACTS, BUNDLE, FEATURES_DIR, TEST_PREDICTIONS, main as training_main, select_candidate
from handover.sensor_parser import FLAT_RECORDING_ERROR, is_flat_recording
from health_monitoring.unified_interface import DATASET_HANDOVER, DATASET_UCI, UnifiedHealthInterface
from preprocessing.phase5_dataset import ROOT, load_task
from test_phase6_handover import npy, trial_files, write_archive, write_labels

HSR, KINOVA = 'Toyota HSR', 'Kinova Gen3'
R2H, H2R = 'robot to human handover', 'human to robot handover'
FAST = Candidate('Logistic_Regression', (('C', 1.0),), 'global')


def flat_files(seed=0):
    files = trial_files(seed); files['wrench.npy'] = npy(np.ones((20, 6))); return files


def table(n=80, seed=0, partition='training', robots=(HSR, KINOVA)):
    rng = np.random.default_rng(seed)
    outcome = np.arange(n) % 4
    values = rng.normal(size=(n, len(feature_names()))) + outcome[:, None]
    frame = pd.DataFrame(values, columns=feature_names())
    return frame.assign(key=[f'{partition}/trial{i:04d}' for i in range(n)], partition=partition, trial=[f'trial{i:04d}' for i in range(n)],
                        robot=[robots[i % len(robots)] for i in range(n)], task=[(R2H, H2R)[i % 2] for i in range(n)], outcome=outcome, duration_s=rng.uniform(5, 20, n))


@pytest.fixture(scope='module')
def saved():
    return {name: pd.read_csv(FEATURES_DIR / f'{name}_features.csv') for name in ('training', 'val', 'test')}


@pytest.fixture(scope='module')
def predictions():
    return pd.read_csv(TEST_PREDICTIONS)


@pytest.fixture(scope='module')
def interface():
    return UnifiedHealthInterface()


def observation(seconds=6.0):
    t = np.arange(0, seconds, .01); rng = np.random.default_rng(3)
    return {'wrench': np.cumsum(rng.normal(size=(t.size, 6)), axis=0) * .01, 'timestamps': t}


# Flat-recording rule and training gate
def test_flat_recording_rule():
    assert is_flat_recording(np.ones((10, 6))) and not is_flat_recording(np.random.default_rng(0).normal(size=(10, 6)))


def test_one_constant_channel_is_not_a_flat_recording():
    w = np.random.default_rng(0).normal(size=(10, 6)); w[:, 0] = 1
    assert not is_flat_recording(w)


def test_gate_accepts_flat_recordings_as_explicit_exclusions(tmp_path):
    write_archive(tmp_path / 'training_set.tar.gz', {'trial0001': trial_files(1), 'trial0002': flat_files()})
    result = assess_training_archive(tmp_path, ['trial0001', 'trial0002'])
    assert result['status'] == STATUS_USABLE and result['excluded_flat_trials'] == ['trial0002'] and result['valid_trials'] == 1


def test_gate_stays_blocked_for_other_invalid_trials(tmp_path):
    broken = trial_files(2); broken.pop('wrench_ts.npy')
    write_archive(tmp_path / 'training_set.tar.gz', {'trial0001': flat_files(), 'trial0002': broken})
    assert assess_training_archive(tmp_path, ['trial0001', 'trial0002'])['status'] == STATUS_INCOMPLETE


def test_gate_stays_blocked_when_a_trial_is_missing(tmp_path):
    write_archive(tmp_path / 'training_set.tar.gz', {'trial0001': flat_files()})
    assert assess_training_archive(tmp_path, ['trial0001', 'trial0002'])['status'] == STATUS_INCOMPLETE


def test_clean_archive_keeps_complete_status(tmp_path):
    write_archive(tmp_path / 'training_set.tar.gz', {'trial0001': trial_files(1)})
    assert assess_training_archive(tmp_path, ['trial0001'])['status'] == STATUS_COMPLETE


def test_require_training_data_rejects_incomplete_archive(tmp_path):
    for partition, trials in (('training', ['trial0001', 'trial0002']), ('val', ['trial0003']), ('test', ['trial0004'])):
        write_labels(tmp_path, partition, trials)
    write_archive(tmp_path / 'training_set.tar.gz', {'trial0001': trial_files(1)})
    with pytest.raises(TrainingDataMissingError):
        require_training_data(tmp_path)


def test_real_training_gate_records_the_ten_exclusions():
    status = json.loads((ROOT / 'reports' / 'phase6_artifacts' / 'handover_training_archive_status.json').read_text())
    assert status['status'] == STATUS_USABLE and status['valid_trials'] == 327 and len(status['excluded_flat_trials']) == 10 and status['missing_trial_count'] == 0


def test_full_training_archive_is_preferred():
    assert sensor_archive_name(ROOT, 'training') == 'training_set.tar.gz' and sensor_archive_name(ROOT, 'val') == 'val_set.tar.gz'


def test_flat_error_text_is_shared():
    assert 'no usable signal' in FLAT_RECORDING_ERROR


# Feature store and partition access
@pytest.mark.parametrize('partition,purpose', [('training', 'model_selection'), ('val', 'model_training'), ('val', None), ('test', 'model_selection'), ('other', 'model_training')])
def test_wrong_feature_purpose_is_refused(partition, purpose):
    with pytest.raises(PartitionAccessError):
        check_access(ROOT, partition, purpose)


def test_test_features_are_locked_until_models_are_frozen(tmp_path):
    with pytest.raises(PartitionAccessError, match='locked'):
        check_access(tmp_path, 'test', 'frozen_model_evaluation')


def test_wrench_streaming_returns_each_trial(tmp_path):
    path = write_archive(tmp_path / 'a.tar.gz', {'trial0001': trial_files(1), 'trial0002': trial_files(2)})
    found = {t: (w.shape, ts.shape) for t, w, ts in iter_wrench_recordings(path)}
    assert found == {'trial0001': ((20, 6), (20,)), 'trial0002': ((20, 6), (20,))}


def test_extraction_excludes_flat_recordings_without_using_outcome(tmp_path):
    write_labels(tmp_path, 'training', ['trial0001', 'trial0002'])
    write_archive(tmp_path / 'training_set.tar.gz', {'trial0001': trial_files(1), 'trial0002': flat_files()})
    frame, excluded = extract_partition(tmp_path, 'training', 'model_training')
    assert frame.trial.tolist() == ['trial0001'] and excluded.trial.tolist() == ['trial0002'] and excluded.reason[0] == 'flat wrench recording'


def test_extraction_fails_when_a_labelled_trial_has_no_sensors(tmp_path):
    write_labels(tmp_path, 'training', ['trial0001', 'trial0002'])
    write_archive(tmp_path / 'training_set.tar.gz', {'trial0001': trial_files(1)})
    with pytest.raises(ValueError, match='without sensors'):
        extract_partition(tmp_path, 'training', 'model_training')


# Preprocessing and models
def test_model_features_exclude_duration_proxies_and_leaky_streams():
    assert len(MODEL_FEATURES) == 130 and not [f for f in MODEL_FEATURES if any(w in f for w in ('integrated_square', 'duration', 'human', 'robot_action'))]


def test_candidate_grid_size_is_fixed():
    assert len(candidate_grid()) == 34 and len(candidate_grid(('global',))) == 17


def test_preprocessor_statistics_come_only_from_fitted_rows():
    train, other = table(seed=1), table(seed=2, partition='val')
    first = WrenchPreprocessor('global').fit(train).transform(other)
    changed = other.copy(); changed[list(MODEL_FEATURES)] += 100
    prep = WrenchPreprocessor('global').fit(train)
    assert np.allclose(prep.transform(other), first) and np.allclose(prep.global_stats_[0], train[list(MODEL_FEATURES)].mean().to_numpy())
    assert not np.allclose(prep.transform(changed), first)


def test_per_robot_scaling_centres_each_robot():
    train = table(seed=1); scaled = WrenchPreprocessor('per_robot').fit(train).transform(train)[:, :len(MODEL_FEATURES)]
    assert abs(scaled[train.robot.to_numpy() == HSR].mean()) < 1e-9 and abs(scaled[train.robot.to_numpy() == KINOVA].mean()) < 1e-9


def test_per_robot_scaling_rejects_an_unseen_robot():
    prep = WrenchPreprocessor('per_robot').fit(table(robots=(HSR,)))
    with pytest.raises(ValueError, match='No training statistics'):
        prep.transform(table(robots=(KINOVA,)))


@pytest.mark.parametrize('partition', ['val', 'test'])
def test_models_refuse_to_fit_on_held_out_rows(partition):
    with pytest.raises(ValueError, match='only be fitted on training'):
        HandoverOutcomeModel(FAST).fit(table(partition=partition))


def test_model_learns_a_separable_problem():
    model = HandoverOutcomeModel(FAST).fit(table(seed=1)); other = table(seed=2, partition='val')
    assert classification_metrics(other.outcome, model.predict(other))['accuracy'] > .95


def test_shuffled_labels_do_not_generalise():
    train = table(n=200, seed=1); train['outcome'] = np.random.default_rng(0).permutation(train.outcome.to_numpy()); other = table(n=200, seed=2, partition='val')
    assert classification_metrics(other.outcome, HandoverOutcomeModel(FAST).fit(train).predict(other))['accuracy'] < .45


def test_selection_never_uses_rows_outside_training_and_validation():
    board, chosen = select_candidate(table(seed=1), table(seed=2, partition='val'), [FAST, Candidate('Logistic_Regression', (('C', .1),), 'global')])
    assert len(board) == 2 and chosen.algorithm == 'Logistic_Regression'


def test_signal_explanation_reports_ranked_signals():
    model = HandoverOutcomeModel(FAST).fit(table(seed=1)); effects = model.explain_signals(table(n=1, seed=2, partition='val'), top=3)
    assert len(effects) == 3 and abs(effects[0]['effect']) >= abs(effects[1]['effect'])


def test_explanation_requires_one_recording():
    with pytest.raises(ValueError):
        HandoverOutcomeModel(FAST).fit(table(seed=1)).explain_signals(table(n=2, seed=2, partition='val'))


@pytest.mark.parametrize('kind', ['majority', 'metadata', 'duration'])
def test_baselines_predict_valid_classes(kind):
    assert set(BaselineModel(kind).fit(table(seed=1)).predict(table(seed=2, partition='val'))) <= {0, 1, 2, 3}


def test_unknown_baseline_is_refused():
    with pytest.raises(ValueError):
        BaselineModel('other')


# Metrics
def test_metrics_for_a_perfect_prediction():
    y = [0, 1, 2, 3]; scores = classification_metrics(y, y)
    assert scores['accuracy'] == scores['macro_f1'] == scores['balanced_accuracy'] == scores['failure_detection_f1'] == 1


def test_macro_f1_matches_a_hand_calculation():
    assert classification_metrics([0, 0, 1, 1, 2, 3], [0, 1, 1, 1, 2, 3])['macro_f1'] == pytest.approx((2 / 3 + .8 + 1 + 1) / 4)


def test_failure_detection_treats_all_failures_as_one_class():
    scores = classification_metrics([1, 2, 3, 0], [3, 1, 2, 0])
    assert scores['failure_detection_f1'] == 1 and scores['accuracy'] == .25


def test_bootstrap_is_reproducible_and_bounded():
    y, p = [0, 1, 2, 3] * 5, [0, 1, 2, 0] * 5
    first, second = bootstrap_intervals(y, p, 50), bootstrap_intervals(y, p, 50)
    assert first == second and 0 <= first['macro_f1_ci95'][0] <= first['macro_f1_ci95'][1] <= 1


def test_paired_difference_is_zero_for_identical_models():
    y = [0, 1, 2, 3] * 5
    assert paired_difference(y, y, y, 20) == {'macro_f1_difference': 0, 'ci95_low': 0, 'ci95_high': 0}


def test_result_tables_have_every_class():
    y = [0, 1, 2, 3]
    assert per_class_table(y, y).outcome.tolist() == list(CLASS_NAMES) and confusion_table(y, y).to_numpy().trace() == 4


# Saved experiment
def test_frozen_bundle_matches_its_manifest():
    manifest = json.loads((ROOT / FROZEN_MANIFEST).read_text())
    assert hashlib.sha256(BUNDLE.read_bytes()).hexdigest() == manifest['bundle_sha256'] and manifest['fitted_on'] == 'training partition only'
    assert manifest['training_trials'] == 327 and manifest['validation_trials'] == 100 and manifest['candidates_compared'] == 34


def test_saved_partitions_are_disjoint_and_have_expected_sizes(saved):
    assert {k: len(v) for k, v in saved.items()} == {'training': 327, 'val': 100, 'test': 148}
    keys = [set(v.key) for v in saved.values()]
    assert not (keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2])


def test_excluded_recordings_are_never_scored(predictions):
    excluded = pd.concat(pd.read_csv(FEATURES_DIR / f'{p}_excluded.csv') for p in ('training', 'val', 'test'))
    assert len(excluded) == 14 and set(excluded.robot) == {HSR} and not set(excluded.key) & set(predictions.key)


def test_saved_predictions_can_be_reproduced_from_the_frozen_bundle(saved, predictions):
    bundle, _ = load_frozen_bundle()
    rebuilt = build_predictions(saved['test'], bundle)
    merged = predictions.merge(rebuilt, on=['experiment', 'key'], suffixes=('', '_new'))
    assert len(merged) == len(predictions) and (merged.y_pred == merged.y_pred_new).all()


def test_saved_metrics_agree_with_saved_predictions(predictions):
    metrics = pd.read_csv(ARTIFACTS / 'test_metrics.csv').set_index('evaluation')
    for name, part in predictions.groupby('experiment'):
        assert metrics.loc[name, 'macro_f1'] == pytest.approx(classification_metrics(part.y_true, part.y_pred)['macro_f1'])


def test_cross_robot_experiments_score_only_the_other_robot(predictions):
    for name, robot in (('cross_HSR_to_Kinova_no_adaptation', KINOVA), ('cross_HSR_to_Kinova_target_normalised', KINOVA), ('cross_Kinova_to_HSR_no_adaptation', HSR), ('cross_Kinova_to_HSR_target_normalised', HSR)):
        assert set(predictions[predictions.experiment == name].robot) == {robot}


def test_source_models_were_fitted_on_one_robot_without_a_robot_indicator():
    bundle, _ = load_frozen_bundle()
    assert {r: m.use_robot_indicator for r, m in bundle['source_models'].items()} == {HSR: False, KINOVA: False}


def test_coverage_counts_all_labelled_test_trials():
    coverage = json.loads((ARTIFACTS / 'test_coverage.json').read_text())
    assert coverage['labelled_trials'] == 151 and coverage['scored_trials'] == 148 and coverage['accuracy_counting_excluded_as_wrong'] < coverage['accuracy_on_scored_trials']


def test_models_cannot_be_selected_again_after_test_evaluation():
    with pytest.raises(RuntimeError, match='must not be selected again'):
        training_main()


def test_main_model_is_scored_on_every_usable_test_trial(saved, predictions):
    assert set(predictions[predictions.experiment == MAIN].key) == set(saved['test'].key)


# Unified interface
def test_handover_prediction_completes_with_the_frozen_model(interface):
    result = interface.predict(DATASET_HANDOVER, 'R2H', observation(), robot_platform=HSR)
    manifest = json.loads((ROOT / FROZEN_MANIFEST).read_text())
    assert result.prediction_status == 'COMPLETED' and result.input_validation_status == 'VALID' and result.model_identifier == manifest['model_id']
    assert result.predicted_failure_category in ('success', 'no approach', 'no grasp', 'drop') and 0 <= result.prediction_confidence <= 1
    assert len(result.important_sensor_features) == 5 and result.execution_status in ('HANDOVER_SUCCESS', 'HANDOVER_FAILURE')


def test_handover_outcome_names_follow_the_task(interface):
    result = interface.predict(DATASET_HANDOVER, 'H2R', observation(), robot_platform=KINOVA)
    assert result.predicted_failure_category in ('success', 'no approach', 'no release', 'drop') and 'does not predict failures in advance' in result.message


def test_handover_does_not_claim_anomaly_or_severity_scores(interface):
    result = interface.predict(DATASET_HANDOVER, 'R2H', observation(), robot_platform=HSR)
    assert result.anomaly_score is None and result.experimental_abnormality_severity is None


def test_handover_rejects_an_unknown_model_identifier(interface):
    result = interface.predict(DATASET_HANDOVER, 'R2H', observation(), robot_platform=HSR, model_id='other')
    assert result.prediction_status == 'REJECTED' and result.predicted_failure_category is None


def test_tampered_model_bundle_is_not_used(interface, tmp_path):
    shutil.copy(ROOT / FROZEN_MANIFEST, tmp_path / 'frozen_manifest.json')
    joblib.dump({'main': None}, tmp_path / 'handover_models.joblib')
    result = UnifiedHealthInterface(interface.uci_engine, handover_model_dir=tmp_path).predict(DATASET_HANDOVER, 'R2H', observation(), robot_platform=HSR)
    assert result.prediction_status == 'BLOCKED' and result.predicted_failure_category is None


def test_uci_predictions_still_work_after_phase7(interface):
    result = interface.predict(DATASET_UCI, 'LP1', load_task('LP1').matrices[30])
    assert result.prediction_status == 'COMPLETED' and result.predicted_failure_category
