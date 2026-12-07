from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

import evaluation.nested_cross_validation as ncv
from feature_engineering.corrected_features import extract_features
from models.model_selection import ALGORITHMS, Candidate, build_pipeline, candidate_grid, fit_pipeline
from preprocessing.phase5_dataset import ROOT, TASKS, load_task

REPORTS = ROOT / 'reports'


def tree(depth):
    return Candidate('physics_13', 'Decision_Tree', 'all', (('max_depth', depth), ('min_samples_leaf', 1)))


def run_small_fold(data, train, test, monkeypatch):
    monkeypatch.setattr(ncv, 'REPRESENTATIONS', ('physics_13',))
    monkeypatch.setattr(ncv, 'ALGORITHMS', ('Decision_Tree',))
    features = {'physics_13': extract_features(data.matrices, 'physics_13')}
    return ncv.run_outer_fold(data, features, 'overlap', 0, 0, train, test, [tree(1), tree(3), tree(5)], 42)


def test_grid_covers_all_required_algorithms_and_representations():
    grid = candidate_grid()
    assert {c.algorithm for c in grid} == set(ALGORITHMS) and len(ALGORITHMS) == 8
    assert {c.representation for c in grid} == {'raw_90', 'statistical_90', 'physics_13', 'combined_122'}


def test_dummy_is_not_a_selectable_candidate():
    assert 'Dummy_Most_Frequent' not in {c.algorithm for c in candidate_grid()}


def test_best_candidate_prefers_macro_f1_then_balanced_accuracy():
    a, b, c = tree(1), tree(3), tree(5)
    assert ncv.best_candidate({a: (0.7, 0.9), b: (0.8, 0.6), c: (0.8, 0.7)}) == c


def test_best_candidate_breaks_exact_ties_by_listed_order():
    a, b = tree(1), tree(3)
    assert ncv.best_candidate({a: (0.8, 0.7), b: (0.8, 0.7)}) == a


def test_outer_test_labels_cannot_change_model_selection(monkeypatch):
    data = load_task('LP1')
    train, test = ncv.grouped_splits(data.labels, data.overlap_groups, 5, 42)[0]
    baseline = run_small_fold(data, train, test, monkeypatch)
    altered = data.labels.copy()
    altered[test] = np.roll(altered[test], 1)
    assert not np.array_equal(altered[test], data.labels[test])
    changed = run_small_fold(replace(data, labels=altered), train, test, monkeypatch)
    columns = ['selected_params', 'inner_selection_f1_macro', 'inner_selection_balanced_accuracy']
    a = baseline['folds'].query("evaluation == 'nested_auto_selected'")[columns].reset_index(drop=True)
    b = changed['folds'].query("evaluation == 'nested_auto_selected'")[columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize('k', ['all', 30])
def test_preprocessing_is_learned_from_training_records_only(k):
    data = load_task('LP5')
    X = extract_features(data.matrices, 'combined_122')
    train, test = ncv.grouped_splits(data.labels, data.overlap_groups, 5, 42)[0]
    candidate = Candidate('combined_122', 'Decision_Tree', k, (('max_depth', 3), ('min_samples_leaf', 1)))
    pipe = fit_pipeline(build_pipeline(candidate), X[train], data.labels[train])
    kept = pipe.named_steps['variance'].get_support()
    assert np.allclose(pipe.named_steps['scaler'].mean_, X[train][:, kept].mean(axis=0))
    assert not np.allclose(pipe.named_steps['scaler'].mean_, X[:, kept].mean(axis=0))


def test_absent_classes_do_not_lower_fold_macro_f1():
    metrics = ncv.classification_metrics(np.array(['a', 'a', 'b']), np.array(['a', 'a', 'b']))
    assert metrics['f1_macro'] == 1.0


def test_macro_auc_matches_a_hand_calculation():
    y = np.array(['a', 'a', 'b', 'b'])
    scores = np.array([[.9, .1], [.2, .8], [.4, .6], [.1, .9]])
    assert ncv.macro_ovr_auc(y, scores, ['a', 'b']) == pytest.approx(0.75)


def test_inner_scoring_is_reproducible():
    data = load_task('LP2')
    X = extract_features(data.matrices, 'physics_13')
    splits = ncv.grouped_splits(data.labels, data.overlap_groups, 3, 42)
    c = Candidate('physics_13', 'Random_Forest', 'all', (('max_depth', 6), ('min_samples_leaf', 1), ('n_estimators', 50)))
    assert ncv.inner_score(c, X, data.labels, splits, data.classes, 42) == ncv.inner_score(c, X, data.labels, splits, data.classes, 42)


def test_nested_results_contain_every_outer_fold():
    results = pd.read_csv(REPORTS / 'nested_cv_results.csv')
    assert (results.groupby('task').size() == 25).all() and set(results.task) == set(TASKS)
    assert results.groupby(['task', 'repeat']).outer_fold.nunique().eq(5).all()


def test_nested_results_report_selection_separately_from_evaluation():
    results = pd.read_csv(REPORTS / 'nested_cv_results.csv')
    assert {'inner_selection_f1_macro', 'outer_test_f1_macro', 'outer_test_balanced_accuracy'} <= set(results.columns)


def test_nested_results_are_valid_probabilities():
    results = pd.read_csv(REPORTS / 'nested_cv_results.csv')
    columns = [c for c in results.columns if c.startswith('outer_test_') and c != 'outer_test_records' and c != 'outer_test_groups']
    assert results[columns].dropna(axis=1, how='all').apply(lambda s: s.between(0, 1).all()).all()


def test_nested_summary_matches_fold_results():
    summary = pd.read_csv(REPORTS / 'phase5_artifacts' / 'nested_cv_summary.csv').set_index('task')
    results = pd.read_csv(REPORTS / 'nested_cv_results.csv')
    means = results.groupby('task').outer_test_f1_macro.mean()
    assert np.allclose(summary.loc[means.index, 'fold_mean_f1_macro'], means)
