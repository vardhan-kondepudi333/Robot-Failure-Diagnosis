"""Shared train, select and evaluate routines for the Phase 8A datasets.

Every dataset supplies its own partitions. Models are fitted on training rows, compared on
validation rows, and scored once on test rows.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, OneClassSVM

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / 'reports' / 'phase8a_artifacts'
MODELS = ROOT / 'models' / 'saved' / 'phase8a'
PROCESSED = ROOT / 'data' / 'processed'
MAX_KERNEL_ROWS = 5000

CANDIDATES = {
    'Logistic_Regression': [{'C': c} for c in (0.1, 1.0, 10.0)],
    'SVM_RBF': [{'C': c} for c in (1.0, 10.0)],
    'Random_Forest': [{'min_samples_leaf': m} for m in (1, 5)],
    'Extra_Trees': [{'min_samples_leaf': m} for m in (1, 5)],
    'Gradient_Boosting': [{'learning_rate': l} for l in (0.05, 0.1)],
    'KNN': [{'n_neighbors': k} for k in (5, 15)],
}


class PartitionError(ValueError):
    """Raised when partitions overlap or a partition cannot support the requested task."""


def make_model(algorithm: str, params: dict):
    if algorithm == 'Logistic_Regression':
        model = LogisticRegression(max_iter=3000, class_weight='balanced', random_state=SEED, **params)
    elif algorithm == 'SVM_RBF':
        model = SVC(kernel='rbf', class_weight='balanced', random_state=SEED, **params)
    elif algorithm == 'Random_Forest':
        model = RandomForestClassifier(n_estimators=300, class_weight='balanced_subsample', random_state=SEED, n_jobs=-1, **params)
    elif algorithm == 'Extra_Trees':
        model = ExtraTreesClassifier(n_estimators=300, class_weight='balanced', random_state=SEED, n_jobs=-1, **params)
    elif algorithm == 'Gradient_Boosting':
        model = HistGradientBoostingClassifier(max_iter=200, max_depth=4, class_weight='balanced', random_state=SEED, **params)
    elif algorithm == 'KNN':
        model = KNeighborsClassifier(n_jobs=-1, **params)
    else:
        raise ValueError(f'Unknown algorithm {algorithm!r}.')
    return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), model)


def check_partitions(frame: pd.DataFrame, label: str | None = 'label') -> None:
    """Confirm that train, validation and test share no group and that each exists."""
    missing = {'train', 'val', 'test'} - set(frame.partition)
    if missing:
        raise PartitionError(f'Missing partitions: {sorted(missing)}.')
    groups = {p: set(frame.loc[frame.partition == p, 'group']) for p in ('train', 'val', 'test')}
    if groups['train'] & groups['val'] or groups['train'] & groups['test'] or groups['val'] & groups['test']:
        raise PartitionError('The same group appears in more than one partition.')
    if label is not None:
        classes = set(frame[label])
        for p in ('train', 'val', 'test'):
            absent = classes - set(frame.loc[frame.partition == p, label])
            if absent:
                raise PartitionError(f'{p} has no rows for classes {sorted(map(str, absent))}.')


def _limit(x: np.ndarray, y: np.ndarray, algorithm: str) -> tuple[np.ndarray, np.ndarray]:
    """Keep kernel and neighbour models tractable with a stratified training subsample."""
    if algorithm not in ('SVM_RBF', 'KNN') or len(y) <= MAX_KERNEL_ROWS:
        return x, y
    rng = np.random.default_rng(SEED)
    keep = []
    for value in np.unique(y):
        idx = np.flatnonzero(y == value)
        keep.append(rng.choice(idx, max(2, int(round(MAX_KERNEL_ROWS * len(idx) / len(y)))), replace=False))
    keep = np.sort(np.concatenate(keep))
    return x[keep], y[keep]


def class_scores(model, x: np.ndarray, classes) -> np.ndarray:
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(x)
    values = model.decision_function(x)
    if values.ndim == 1:
        return np.column_stack([-values, values])
    return np.exp(values) / np.exp(values).sum(axis=1, keepdims=True)


def classification_scores(y_true, y_pred, scores=None, classes=None) -> dict:
    labels = sorted(set(y_true) | set(y_pred)) if classes is None else list(classes)
    out = {'n': int(len(y_true)), 'accuracy': accuracy_score(y_true, y_pred), 'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
           'macro_f1': f1_score(y_true, y_pred, average='macro', labels=labels, zero_division=0), 'weighted_f1': f1_score(y_true, y_pred, average='weighted', labels=labels, zero_division=0),
           'macro_precision': precision_score(y_true, y_pred, average='macro', labels=labels, zero_division=0), 'macro_recall': recall_score(y_true, y_pred, average='macro', labels=labels, zero_division=0), 'roc_auc': np.nan}
    if scores is not None and len(set(y_true)) == len(labels):
        out['roc_auc'] = roc_auc_score(y_true, scores[:, 1]) if len(labels) == 2 else roc_auc_score(y_true, scores, multi_class='ovr', average='macro', labels=labels)
    return {k: (float(v) if not isinstance(v, int) else v) for k, v in out.items()}


def group_bootstrap(y_true, y_pred, groups, labels, repeats: int = 500) -> dict:
    """Percentile 95% intervals resampling whole groups, so correlated rows stay together."""
    y_true, y_pred, groups = np.asarray(y_true), np.asarray(y_pred), np.asarray(groups)
    index = pd.Series(np.arange(len(groups))).groupby(groups).indices
    members = list(index.values())
    rng = np.random.default_rng(SEED)
    f1, acc = [], []
    for _ in range(repeats):
        chosen = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        f1.append(f1_score(y_true[chosen], y_pred[chosen], average='macro', labels=labels, zero_division=0)); acc.append(np.mean(y_true[chosen] == y_pred[chosen]))
    return {'macro_f1_ci95_low': float(np.quantile(f1, .025)), 'macro_f1_ci95_high': float(np.quantile(f1, .975)), 'accuracy_ci95_low': float(np.quantile(acc, .025)), 'accuracy_ci95_high': float(np.quantile(acc, .975))}


def save_audit(dataset_id: str, audit: dict) -> None:
    folder = PROCESSED / dataset_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')


def save_bundle(name: str, bundle: dict) -> dict:
    MODELS.mkdir(parents=True, exist_ok=True)
    path = MODELS / f'{name}.joblib'
    joblib.dump(bundle, path, compress=3)
    return {'model_path': path.relative_to(ROOT).as_posix(), 'model_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def append_result(file: str, row: dict, keys=('dataset_id', 'task')) -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS / file
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        mask = np.logical_and.reduce([old[k].astype(str) == str(row[k]) for k in keys])
        new = pd.concat([old[~mask], new], ignore_index=True)
    new.to_csv(path, index=False)


def run_classification(dataset_id: str, task: str, frame: pd.DataFrame, features: list[str], label: str = 'label', validation_note: str = '') -> dict:
    """Fit on train, select on validation by macro F1, then score the frozen model once on test."""
    check_partitions(frame, label)
    parts = {p: frame[frame.partition == p] for p in ('train', 'val', 'test')}
    x = {p: parts[p][features].to_numpy(dtype=np.float32) for p in parts}
    y = {p: parts[p][label].to_numpy() for p in parts}
    classes = sorted(set(frame[label]))
    rows, best = [], None
    for algorithm, grid in CANDIDATES.items():
        for params in grid:
            model = make_model(algorithm, params).fit(*_limit(x['train'], y['train'], algorithm))
            pred = model.predict(x['val'])
            score = f1_score(y['val'], pred, average='macro', labels=classes, zero_division=0)
            rows.append({'dataset_id': dataset_id, 'task': task, 'algorithm': algorithm, 'params': json.dumps(params), 'val_macro_f1': score, 'val_balanced_accuracy': balanced_accuracy_score(y['val'], pred)})
            if best is None or score > best[0]:
                best = (score, algorithm, params, model)
    board = pd.DataFrame(rows).sort_values('val_macro_f1', ascending=False)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    board.to_csv(ARTIFACTS / f'leaderboard_{dataset_id}_{task}.csv', index=False)
    val_score, algorithm, params, model = best
    majority = pd.Series(y['train']).value_counts().idxmax()
    baseline = classification_scores(y['test'], np.full(len(y['test']), majority), classes=classes)
    pred = model.predict(x['test'])
    scores = classification_scores(y['test'], pred, class_scores(model, x['test'], classes), classes)
    intervals = group_bootstrap(y['test'], pred, parts['test']['group'].to_numpy(), classes)
    confusion = pd.DataFrame(confusion_matrix(y['test'], pred, labels=classes), index=[f'true: {c}' for c in classes], columns=[f'predicted: {c}' for c in classes])
    confusion.to_csv(ARTIFACTS / f'confusion_{dataset_id}_{task}.csv')
    saved = save_bundle(f'{dataset_id}_{task}', {'pipeline': model, 'features': list(features), 'classes': classes, 'dataset_id': dataset_id, 'task': task, 'algorithm': algorithm, 'params': params})
    row = {'dataset_id': dataset_id, 'task': task, 'task_type': 'classification', 'selected_algorithm': algorithm, 'selected_params': json.dumps(params), 'feature_count': len(features),
           'train_rows': len(y['train']), 'val_rows': len(y['val']), 'test_rows': len(y['test']), 'test_groups': int(parts['test']['group'].nunique()), 'classes': json.dumps([str(c) for c in classes]),
           'val_macro_f1': val_score, **{f'test_{k}': v for k, v in scores.items() if k != 'n'}, **{f'test_{k}': v for k, v in intervals.items()},
           'baseline_majority_macro_f1': baseline['macro_f1'], 'baseline_majority_accuracy': baseline['accuracy'], 'validation_method': validation_note, **saved}
    append_result('model_results.csv', row)
    return row


class MahalanobisDetector:
    """Distance from the normal training distribution using a shrinkage covariance estimate."""

    def fit(self, x):
        self.estimator_ = LedoitWolf().fit(x)
        return self

    def score_samples(self, x):
        return -self.estimator_.mahalanobis(x)


def make_detector(name: str):
    if name == 'Isolation_Forest':
        return IsolationForest(n_estimators=300, random_state=SEED, n_jobs=-1)
    if name == 'One_Class_SVM':
        return OneClassSVM(kernel='rbf', nu=0.05, gamma='scale')
    if name == 'Mahalanobis':
        return MahalanobisDetector()
    raise ValueError(f'Unknown detector {name!r}.')


DETECTORS = ('Isolation_Forest', 'One_Class_SVM', 'Mahalanobis')
PRIMARY_DETECTOR = 'Isolation_Forest'


def anomaly_scores(y_true, flagged, score) -> dict:
    y_true, flagged = np.asarray(y_true, dtype=bool), np.asarray(flagged, dtype=bool)
    tp, fp = int((y_true & flagged).sum()), int((~y_true & flagged).sum())
    fn, tn = int((y_true & ~flagged).sum()), int((~y_true & ~flagged).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'precision': precision, 'recall': recall, 'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            'false_positive_rate': fp / (fp + tn) if fp + tn else float('nan'), 'false_negative_rate': fn / (fn + tp) if fn + tp else float('nan'), 'roc_auc': float(roc_auc_score(y_true, score))}


def run_anomaly(dataset_id: str, task: str, frame: pd.DataFrame, features: list[str], validation_note: str = '', type_column: str | None = None) -> list[dict]:
    """Fit detectors on normal training rows, set thresholds on normal validation rows, and score test rows.

    All detectors are reported. Isolation Forest was chosen in advance as the saved model, so no test result selects a detector.
    """
    check_partitions(frame, None)
    train = frame[(frame.partition == 'train') & (~frame.is_anomaly)]
    val = frame[(frame.partition == 'val') & (~frame.is_anomaly)]
    test = frame[frame.partition == 'test']
    if train.empty or val.empty or test.is_anomaly.nunique() != 2:
        raise PartitionError('Anomaly evaluation needs normal training and validation rows and both classes in test.')
    prep = make_pipeline(SimpleImputer(strategy='median'), StandardScaler()).fit(train[features].to_numpy(dtype=np.float32))
    x_train, x_val, x_test = (prep.transform(p[features].to_numpy(dtype=np.float32)) for p in (train, val, test))
    results = []
    for name in DETECTORS:
        fit_rows = x_train if name != 'One_Class_SVM' or len(x_train) <= MAX_KERNEL_ROWS else x_train[np.random.default_rng(SEED).choice(len(x_train), MAX_KERNEL_ROWS, replace=False)]
        detector = make_detector(name).fit(fit_rows)
        threshold = float(np.quantile(-detector.score_samples(x_val), .95))
        score = -detector.score_samples(x_test)
        row = {'dataset_id': dataset_id, 'task': task, 'detector': name, 'saved_primary_model': name == PRIMARY_DETECTOR, 'threshold_policy': 'q95 of normal validation scores',
               'train_normal_rows': len(train), 'val_normal_rows': len(val), 'test_rows': len(test), 'test_anomalies': int(test.is_anomaly.sum()), **anomaly_scores(test.is_anomaly, score > threshold, score), 'validation_method': validation_note}
        if type_column:
            normal = ~test.is_anomaly.to_numpy()
            per_type = {t: roc_auc_score(np.r_[np.zeros(normal.sum()), np.ones((test[type_column] == t).sum())], np.r_[score[normal], score[(test[type_column] == t).to_numpy()]]) for t in sorted(test.loc[test.is_anomaly, type_column].unique())}
            row['mean_auroc_across_anomaly_types'] = float(np.mean(list(per_type.values())))
            pd.Series(per_type, name='roc_auc').rename_axis('anomaly_type').to_csv(ARTIFACTS / f'anomaly_types_{dataset_id}_{task}_{name}.csv')
        if name == PRIMARY_DETECTOR:
            row.update(save_bundle(f'{dataset_id}_{task}', {'preprocessor': prep, 'detector': detector, 'threshold': threshold, 'features': list(features), 'dataset_id': dataset_id, 'task': task, 'algorithm': name}))
        append_result('anomaly_results.csv', row, keys=('dataset_id', 'task', 'detector'))
        results.append(row)
    return results
