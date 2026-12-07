import re

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from feature_engineering.corrected_features import (CHANNELS, count_sign_changes, extract_features, feature_names,
                                                    validate_matrices)
from feature_engineering.time_series_features import extract_time_series_features
from preprocessing.phase5_dataset import ROOT, TASKS, load_task

AUDIT = ROOT / 'reports' / 'phase5_artifacts' / 'feature_formula_audit.csv'


def constant_window(*values):
    return np.tile(np.array(values, dtype=float), (15, 1))


def feature(matrix, name, representation='combined_122'):
    return extract_features(matrix, representation)[0, feature_names(representation).index(name)]


def test_resultant_force_formula():
    m = constant_window(3, 4, 12, 0, 0, 0)
    assert feature(m, 'F_resultant_max') == pytest.approx(13.0)
    assert feature(m, 'F_resultant_mean') == pytest.approx(13.0)
    assert feature(m, 'F_resultant_std') == pytest.approx(0.0)


def test_resultant_torque_formula():
    m = constant_window(0, 0, 0, 2, 3, 6)
    assert feature(m, 'T_resultant_max') == pytest.approx(7.0)


def test_sum_of_squares_formula():
    m = constant_window(3, 4, 0, 1, 2, 2)
    assert feature(m, 'F_resultant_sum_squares') == pytest.approx(15 * 25)
    assert feature(m, 'T_resultant_sum_squares') == pytest.approx(15 * 9)
    assert feature(m, 'Fx_sum_squares') == pytest.approx(15 * 9)


def test_temporal_slope_recovers_a_known_line():
    m = np.zeros((15, 6)); m[:, 0] = 5 + 2.5 * np.arange(15)
    assert feature(m, 'Fx_temporal_slope') == pytest.approx(2.5)
    assert feature(m, 'Fx_early_late_delta') == pytest.approx(2.5 * 10)


def test_resultant_slope_recovers_a_known_line():
    m = np.zeros((15, 6)); m[:, 2] = 10 + 4.0 * np.arange(15)
    assert feature(m, 'F_resultant_temporal_slope') == pytest.approx(4.0)


def test_cross_channel_coupling_formula():
    m = constant_window(2, 3, 0, 5, 7, 0)
    assert feature(m, 'FxTy_minus_FyTx_sum') == pytest.approx(15 * (2 * 7 - 3 * 5))


def test_step_change_formula():
    m = np.zeros((15, 6)); m[8:, 0] = 40
    assert feature(m, 'F_resultant_max_step_change') == pytest.approx(40)


def test_statistical_moments_match_scipy():
    m = np.random.default_rng(0).integers(-300, 300, (15, 6)).astype(float)
    x = m[:, 2]
    assert feature(m, 'Fz_skew') == pytest.approx(stats.skew(x))
    assert feature(m, 'Fz_kurt') == pytest.approx(stats.kurtosis(x))
    assert feature(m, 'Fz_std') == pytest.approx(np.std(x))
    assert feature(m, 'Fz_rms') == pytest.approx(np.sqrt(np.mean(x ** 2)))


def test_constant_signal_has_defined_moments():
    m = constant_window(9, 9, 9, 9, 9, 9)
    X = extract_features(m, 'combined_122')
    assert np.isfinite(X).all()
    assert feature(m, 'Fx_skew') == 0 and feature(m, 'Fx_kurt') == 0


def test_all_zero_window_has_finite_features():
    X = extract_features(np.zeros((15, 6)), 'combined_122')
    assert np.isfinite(X).all() and feature(np.zeros((15, 6)), 'axial_force_fraction') == 0


@pytest.mark.parametrize('signal,expected', [([1, -1, 1, -1], 3), ([1, 0, -1], 1), ([1, 0, 1], 0), ([0, 0, 0], 0), ([-2, -3], 0)])
def test_sign_change_counting(signal, expected):
    assert count_sign_changes(np.array(signal, dtype=float)) == expected


def test_legacy_zero_crossing_bug_is_fixed():
    m = np.zeros((15, 6)); m[:, 0] = [(-1) ** i for i in range(15)]
    assert extract_time_series_features(m)['Fx_zero_crossings'] == 14
    assert feature(m, 'Fx_zero_crossings') == 14


def test_force_and_torque_fractions_are_bounded():
    for task in TASKS:
        X = extract_features(load_task(task).matrices, 'physics_13')
        names = feature_names('physics_13')
        for name in ('axial_force_fraction', 'torsional_torque_fraction'):
            assert X[:, names.index(name)].min() >= 0 and X[:, names.index(name)].max() <= 1


@pytest.mark.parametrize('representation,size', [('raw_90', 90), ('statistical_90', 90), ('physics_13', 13), ('combined_122', 122)])
def test_feature_dimensions_and_names_align(representation, size):
    names = feature_names(representation)
    assert len(names) == len(set(names)) == size
    assert extract_features(np.zeros((2, 15, 6)), representation).shape == (2, size)


def test_raw_feature_order_is_time_then_channel():
    m = np.arange(90, dtype=float).reshape(15, 6)
    assert extract_features(m, 'raw_90')[0, feature_names('raw_90').index('Tz_t2')] == m[1, 5]


def test_feature_order_is_stable():
    names = feature_names('combined_122')
    assert names[0] == 'Fx_mean' and names[90] == 'F_resultant_max' and names[-1] == 'F_resultant_temporal_slope'


def test_no_feature_name_implies_calibrated_physics():
    pattern = re.compile(r'kinetic|impulse|newton|joule|rotational_energy|power', re.I)
    assert not [n for n in feature_names('combined_122') if pattern.search(n)]


@pytest.mark.parametrize('shape', [(14, 6), (15, 5), (90,)])
def test_invalid_dimensions_are_rejected(shape):
    with pytest.raises(ValueError):
        validate_matrices(np.zeros(shape))


@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_non_finite_values_are_rejected(bad):
    m = np.zeros((15, 6)); m[3, 2] = bad
    with pytest.raises(ValueError):
        extract_features(m)


def test_unknown_representation_is_rejected():
    with pytest.raises(ValueError):
        extract_features(np.zeros((15, 6)), 'unknown')


def test_saved_audit_verified_all_122_features():
    audit = pd.read_csv(AUDIT, keep_default_na=False)
    assert len(audit) == 122 and audit.formula_verified.astype(str).eq('True').all()
    assert (audit.nan_count.astype(int) + audit.inf_count.astype(int)).sum() == 0


def test_feature_extraction_is_deterministic():
    m = load_task('LP1').matrices
    assert np.array_equal(extract_features(m), extract_features(m))
