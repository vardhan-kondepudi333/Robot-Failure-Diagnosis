"""Repeated nested, group-aware cross-validation for LP1-LP5.

Outer folds estimate performance and are never used for any choice. Inner folds, drawn
only from outer-training records, choose the representation, algorithm, feature
selection setting and hyperparameters. Selection uses macro F1, then balanced accuracy.

Run:  python -m evaluation.nested_cross_validation --grouping overlap --repeats 3
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

from feature_engineering.corrected_features import extract_features
from models.model_selection import (ALGORITHMS, REPRESENTATIONS, Candidate, build_pipeline,
                                    candidate_grid, fit_pipeline)
from preprocessing.phase5_dataset import ROOT, TASKS, TaskData, load_task

ARTIFACTS = ROOT / 'reports' / 'phase5_artifacts'
OUTER_SPLITS, INNER_SPLITS = 5, 3


def grouped_splits(y, groups, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """StratifiedGroupKFold splits with an explicit zero-overlap check."""
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='The least populated class')
        splits = list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                      .split(np.zeros(len(y)), y, groups))
    for train, test in splits:
        overlap = set(groups[train]) & set(groups[test])
        if overlap:
            raise AssertionError(f'Group leakage across split: {sorted(overlap)[:5]}')
    return splits


def classification_metrics(y_true, y_pred, labels=None) -> dict:
    """Metrics restricted to ``labels``; by default the classes present in y_true."""
    labels = sorted(set(np.asarray(y_true).tolist())) if labels is None else list(labels)
    kwargs = {'labels': labels, 'zero_division': 0}
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'balanced_accuracy': recall_score(y_true, y_pred, average='macro', **kwargs),
        'precision_macro': precision_score(y_true, y_pred, average='macro', **kwargs),
        'recall_macro': recall_score(y_true, y_pred, average='macro', **kwargs),
        'f1_macro': f1_score(y_true, y_pred, average='macro', **kwargs),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted', **kwargs),
    }


def class_scores(pipeline, X, classes: list[str]) -> np.ndarray:
    """Per-class scores aligned to ``classes``; classes unseen in training score lowest."""
    clf_classes = list(pipeline.classes_)
    if hasattr(pipeline, 'predict_proba'):
        raw = pipeline.predict_proba(X)
    else:
        decision = pipeline.decision_function(X)
        raw = np.column_stack([-decision, decision]) if decision.ndim == 1 else decision
    out = np.full((len(X), len(classes)), raw.min() - 1.0)
    for j, c in enumerate(clf_classes):
        out[:, classes.index(c)] = raw[:, j]
    return out


def macro_ovr_auc(y_true, scores, classes: list[str]) -> float:
    """Macro one-vs-rest ROC-AUC over classes with positives and negatives in y_true."""
    aucs = []
    y_true = np.asarray(y_true)
    for j, c in enumerate(classes):
        positive = y_true == c
        if 0 < positive.sum() < len(y_true):
            aucs.append(roc_auc_score(positive, scores[:, j]))
    return float(np.mean(aucs)) if aucs else float('nan')


def inner_score(candidate: Candidate, X, y, splits, classes, seed) -> tuple[float, float]:
    """Pooled out-of-fold macro F1 and balanced accuracy for one candidate."""
    template = build_pipeline(candidate, seed)
    predicted = np.empty(len(y), dtype=object)
    for train, val in splits:
        predicted[val] = fit_pipeline(clone(template), X[train], y[train]).predict(X[val])
    m = classification_metrics(y.astype(object), predicted, labels=sorted(set(y.tolist())))
    return m['f1_macro'], m['balanced_accuracy']


def best_candidate(scores: dict) -> Candidate:
    """Highest macro F1, then balanced accuracy; first-listed candidate wins exact ties."""
    return max(scores, key=lambda c: (round(scores[c][0], 10), round(scores[c][1], 10)))


def run_outer_fold(data: TaskData, features: dict, grouping: str, repeat: int, fold: int,
                   train: np.ndarray, test: np.ndarray, grid: list[Candidate], seed: int) -> dict:
    warnings.filterwarnings('ignore')
    y, groups, classes = data.labels, data.groups(grouping), data.classes
    y_train, y_test = y[train], y[test]
    inner_splits = grouped_splits(y_train, groups[train], INNER_SPLITS, seed + 1000 * repeat + fold)

    inner_results = {}
    for candidate in grid:
        inner_results[candidate] = inner_score(candidate, features[candidate.representation][train],
                                               y_train, inner_splits, classes, seed)

    chosen = {('AUTO', 'AUTO'): best_candidate(inner_results)}
    for representation in REPRESENTATIONS:
        for algorithm in ALGORITHMS:
            family = {c: s for c, s in inner_results.items()
                      if c.representation == representation and c.algorithm == algorithm}
            chosen[(representation, algorithm)] = best_candidate(family)

    predictions, fold_rows = [], []
    fitted = {}
    for (representation, algorithm), candidate in chosen.items():
        if candidate not in fitted:
            pipe = fit_pipeline(build_pipeline(candidate, seed), features[candidate.representation][train], y_train)
            X_test = features[candidate.representation][test]
            fitted[candidate] = (pipe.predict(X_test), class_scores(pipe, X_test, classes))
        y_pred, scores = fitted[candidate]
        metrics = classification_metrics(y_test, y_pred)
        fold_rows.append({
            'task': data.task, 'grouping': grouping, 'repeat': repeat, 'outer_fold': fold,
            'evaluation': 'nested_auto_selected' if representation == 'AUTO' else 'nested_family',
            'family_representation': representation, 'family_algorithm': algorithm,
            'selected_representation': candidate.representation, 'selected_algorithm': candidate.algorithm,
            'selected_select_k': candidate.select_k, 'selected_params': json.dumps(dict(candidate.params)),
            'inner_selection_f1_macro': inner_results[candidate][0],
            'inner_selection_balanced_accuracy': inner_results[candidate][1],
            'outer_train_records': len(train), 'outer_test_records': len(test),
            'outer_train_groups': len(set(groups[train])), 'outer_test_groups': len(set(groups[test])),
            'classes_in_outer_test': len(set(y_test.tolist())),
            'roc_auc_ovr_macro': macro_ovr_auc(y_test, scores, classes), **metrics,
        })
        predictions.append(pd.DataFrame({
            'task': data.task, 'grouping': grouping, 'repeat': repeat, 'outer_fold': fold,
            'family_representation': representation, 'family_algorithm': algorithm,
            'record_id': data.record_ids[test], 'group': groups[test], 'y_true': y_test, 'y_pred': y_pred,
        }))

    dummy = pd.Series(y_train).mode().sort_values().iloc[0]
    y_dummy = np.full(len(test), dummy, dtype=object)
    fold_rows.append({
        'task': data.task, 'grouping': grouping, 'repeat': repeat, 'outer_fold': fold,
        'evaluation': 'baseline_most_frequent', 'family_representation': 'none',
        'family_algorithm': 'Dummy_Most_Frequent', 'selected_representation': 'none',
        'selected_algorithm': 'Dummy_Most_Frequent', 'selected_select_k': 'none', 'selected_params': '{}',
        'outer_train_records': len(train), 'outer_test_records': len(test),
        'outer_train_groups': len(set(groups[train])), 'outer_test_groups': len(set(groups[test])),
        'classes_in_outer_test': len(set(y_test.tolist())), 'roc_auc_ovr_macro': 0.5,
        **classification_metrics(y_test.astype(object), y_dummy),
    })
    predictions.append(pd.DataFrame({
        'task': data.task, 'grouping': grouping, 'repeat': repeat, 'outer_fold': fold,
        'family_representation': 'none', 'family_algorithm': 'Dummy_Most_Frequent',
        'record_id': data.record_ids[test], 'group': groups[test], 'y_true': y_test, 'y_pred': y_dummy,
    }))
    return {'folds': pd.DataFrame(fold_rows), 'predictions': pd.concat(predictions, ignore_index=True)}


def run_task(task: str, grouping: str, repeats: int, seed: int, n_jobs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = load_task(task)
    features = {r: extract_features(data.matrices, r) for r in REPRESENTATIONS}
    grid = candidate_grid()
    groups = data.groups(grouping)
    jobs = []
    for repeat in range(repeats):
        for fold, (train, test) in enumerate(grouped_splits(data.labels, groups, OUTER_SPLITS, seed + repeat)):
            jobs.append(delayed(run_outer_fold)(data, features, grouping, repeat, fold, train, test, grid, seed))
    results = Parallel(n_jobs=n_jobs, verbose=0)(jobs)
    return (pd.concat([r['folds'] for r in results], ignore_index=True),
            pd.concat([r['predictions'] for r in results], ignore_index=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grouping', choices=['overlap', 'hash'], default='overlap')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-jobs', type=int, default=14)
    parser.add_argument('--tasks', nargs='*', default=list(TASKS))
    args = parser.parse_args()

    out = ARTIFACTS / f'nested_{args.grouping}'
    out.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        started = time.time()
        folds, predictions = run_task(task, args.grouping, args.repeats, args.seed, args.n_jobs)
        folds.to_csv(out / f'{task}_folds.csv', index=False)
        predictions.to_csv(out / f'{task}_predictions.csv.gz', index=False)
        auto = folds[folds.evaluation == 'nested_auto_selected']
        print(f'{task} [{args.grouping}] done in {time.time() - started:.0f}s; '
              f'outer macro F1 mean={auto.f1_macro.mean():.4f}', flush=True)


if __name__ == '__main__':
    main()
