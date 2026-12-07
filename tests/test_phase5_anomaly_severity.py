import json

import numpy as np
import pandas as pd
import pytest

import anomaly_detection.validated_anomaly as va
from preprocessing.phase5_dataset import NORMAL_LABEL, ROOT, load_task
from severity_estimation.severity_index import ExperimentalAbnormalitySeverityIndex, PhysicalSeverityIndex
from severity_estimation.severity_reanalysis import cliffs_delta, jonckheere

ARTIFACTS = ROOT / 'reports' / 'phase5_artifacts'
RESULTS = ROOT / 'reports' / 'validated_anomaly_results.csv'


def normal_data(n=30, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 8)), np.array([f'g{i}' for i in range(n)])


def test_binary_metrics_hand_calculation():
    m = va.binary_metrics([0, 0, 0, 0, 1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1, 1, 1, 0, 0])
    assert (m['tn'], m['fp'], m['fn'], m['tp']) == (3, 1, 2, 4)
    assert m['precision'] == pytest.approx(0.8) and m['recall'] == pytest.approx(4 / 6)
    assert m['false_positive_rate'] == pytest.approx(.25) and m['false_negative_rate'] == pytest.approx(2 / 6)
    assert m['specificity'] == pytest.approx(.75)


@pytest.mark.parametrize('method', ['Isolation_Forest', 'One_Class_SVM'])
def test_threshold_is_reproducible(method):
    X, g = normal_data()
    assert va.oof_normal_threshold(method, X, g) == va.oof_normal_threshold(method, X, g)


def test_threshold_requires_two_normal_groups():
    X, _ = normal_data(6)
    with pytest.raises(ValueError):
        va.oof_normal_threshold('Isolation_Forest', X, np.array(['same'] * 6))


def test_threshold_signature_has_no_label_input():
    import inspect
    assert list(inspect.signature(va.oof_normal_threshold).parameters) == ['method', 'X_normal', 'groups_normal', 'seed', 'quantile']


def test_detectors_are_trained_on_normal_records_only(monkeypatch):
    data = load_task('LP1')
    y = (data.labels != NORMAL_LABEL['LP1']).astype(int)
    X = np.random.default_rng(0).normal(size=(len(y), 5))
    train, test = next(iter(va.StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, data.overlap_groups)))
    sizes = []
    real = va.make_detector
    def spy(method, seed=42):
        detector = real(method, seed); original = detector.fit
        detector.fit = lambda A: (sizes.append(len(A)), original(A))[1]
        return detector
    monkeypatch.setattr(va, 'make_detector', spy)
    monkeypatch.setattr(va, 'feature_names', lambda r: ['F_resultant_max'] + [f'x{i}' for i in range(4)])
    va.run_fold('LP1', {'combined_122': X}, y, data.overlap_groups, 0, 0, train, test, 42)
    assert sizes and max(sizes) == int((y[train] == 0).sum())


def test_saved_anomaly_rates_are_internally_consistent():
    r = pd.read_csv(RESULTS)
    assert np.allclose(r.false_positive_rate + r.specificity, 1)
    assert np.allclose(r.false_negative_rate + r.recall, 1)
    assert r.roc_auc_mean_of_folds.between(0, 1).all()


def test_one_deployment_config_per_task_was_prespecified():
    r = pd.read_csv(RESULTS)
    chosen = r[r.prespecified_deployment_config]
    assert len(chosen) == 4 and set(chosen.method) == {'Isolation_Forest'} and set(chosen.threshold_policy) == {'oof_normal_q95'}


def test_legacy_results_were_actually_reproduced():
    assert pd.read_csv(ARTIFACTS / 'anomaly_legacy_reproduction.csv').reproduced_within_0_0001.all()


def test_severity_formula_hand_calculation():
    m = np.zeros((15, 6)); m[:, 2] = 60; m[:, 5] = 15
    expected = 0.4 * 1 + 0.3 * (15 * 3600 / 50000) + 0.3 * 1
    assert ExperimentalAbnormalitySeverityIndex().score(m)[0] == pytest.approx(expected)


def test_new_index_matches_original_formula_on_real_records():
    m = load_task('LP3').matrices
    old = PhysicalSeverityIndex().compute_dataset_severity(m).psi_score.to_numpy()
    assert np.allclose(np.round(ExperimentalAbnormalitySeverityIndex().score(m), 4), old, atol=1.1e-4)


def test_severity_components_sum_to_index():
    index = ExperimentalAbnormalitySeverityIndex(); m = load_task('LP1').matrices
    c = index.components(m)
    assert np.allclose(c.force_term + c.squared_force_term + c.torque_term, index.score(m))


def test_zero_window_scores_zero():
    assert ExperimentalAbnormalitySeverityIndex().score(np.zeros((15, 6)))[0] == 0


@pytest.mark.parametrize('bad', [np.zeros((14, 6)), np.full((15, 6), np.nan)])
def test_severity_rejects_invalid_input(bad):
    with pytest.raises(ValueError):
        ExperimentalAbnormalitySeverityIndex().score(bad)


def test_reference_percentile_and_description():
    index = ExperimentalAbnormalitySeverityIndex(); ref = np.arange(1, 101, dtype=float)
    assert index.reference_percentile(50, ref) == 50
    assert index.describe(500, ref) == 'Above all normal reference records'
    assert not any(w in index.describe(500, ref).lower() for w in ('damage', 'catastrophic', 'newton'))


def test_saved_lp3_class_means_match_raw_recalculation():
    data = load_task('LP3'); scores = ExperimentalAbnormalitySeverityIndex().score(data.matrices)
    saved = pd.read_csv(ARTIFACTS / 'severity_class_statistics.csv').query("task == 'LP3'").set_index('label')['mean']
    for label, value in saved.items():
        assert scores[data.labels == label].mean() == pytest.approx(value)


def test_lost_mean_below_moved_mean_is_reported_not_hidden():
    result = json.loads((ARTIFACTS / 'severity_lp3_analysis.json').read_text())
    assert result['lost_vs_moved']['lost_mean'] < result['lost_vs_moved']['moved_mean']
    assert result['ordinal_tests']['observed_means_strictly_increasing'] is False


def test_jonckheere_statistic_hand_calculation():
    assert jonckheere(np.array([1., 2., 3., 4.]), np.array([0, 0, 1, 1])) == 4


def test_cliffs_delta_hand_calculation():
    assert cliffs_delta([1, 2], [3, 4]) == 1 and cliffs_delta([3, 4], [1, 2]) == -1
