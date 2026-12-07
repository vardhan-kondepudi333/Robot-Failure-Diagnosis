"""Independent re-validation of the anomaly detectors.

Protocol: repeated 5-fold StratifiedGroupKFold on overlap-aware groups. Detectors and
scalers are fitted on normal outer-training records only. Thresholds come from
out-of-fold scores of normal training records, so no failure label and no outer-test
label influences them.

Run:  python -m anomaly_detection.validated_anomaly
"""
from __future__ import annotations

import os
import warnings

os.environ.setdefault('OMP_NUM_THREADS', '1')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from anomaly_detection.isolation_forest import RobotIsolationForest
from anomaly_detection.one_class_svm import RobotOneClassSVM
from evaluation.cross_validation import LeakageFreeSplitter
from feature_engineering.corrected_features import extract_features, feature_names
from preprocessing.phase5_dataset import NORMAL_LABEL, PROCESSED_DIR, ROOT, load_task

ARTIFACTS = ROOT / 'reports' / 'phase5_artifacts'
FIGURES = ROOT / 'reports' / 'figures'
TASKS = ('LP1', 'LP2', 'LP4', 'LP5')  # LP3 has the same sensor records and normal subset as LP2.
REPEATS = 5
TARGET_NORMAL_QUANTILE = 0.95
DEPLOYED = ('combined_122', 'Isolation_Forest', 'oof_normal_q95')


class MagnitudeBaseline:
    """Univariate reference detector: the peak resultant force signal."""

    def __init__(self, index: int):
        self.index = index

    def fit(self, X):
        return self

    def score_samples(self, X):
        return X[:, self.index]

    def predict(self, X):
        raise NotImplementedError('The magnitude baseline has no built-in decision boundary.')


def make_detector(method: str, seed: int = 42):
    if method == 'Isolation_Forest':
        return RobotIsolationForest(contamination=0.05, random_state=seed)
    if method == 'One_Class_SVM':
        return RobotOneClassSVM(nu=0.05, kernel='rbf', gamma='scale')
    raise ValueError(f'Unknown detector {method!r}')


def oof_normal_threshold(method: str, X_normal, groups_normal, seed: int = 42, quantile: float = TARGET_NORMAL_QUANTILE) -> float:
    """Upper quantile of out-of-fold anomaly scores on normal training records."""
    n_groups = len(set(groups_normal))
    if n_groups < 2:
        raise ValueError('At least two normal groups are needed to calibrate a threshold.')
    scores = np.empty(len(X_normal))
    for train, val in GroupKFold(n_splits=min(5, n_groups)).split(X_normal, groups=groups_normal):
        scaler = StandardScaler().fit(X_normal[train])
        detector = make_detector(method, seed).fit(scaler.transform(X_normal[train]))
        scores[val] = detector.score_samples(scaler.transform(X_normal[val]))
    return float(np.quantile(scores, quantile, method='higher'))


def binary_metrics(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    def ratio(a, b):
        return a / b if b else float('nan')
    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    return {
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
        'precision': precision, 'recall': recall,
        'f1': ratio(2 * tp, 2 * tp + fp + fn), 'specificity': ratio(tn, tn + fp),
        'false_positive_rate': ratio(fp, fp + tn), 'false_negative_rate': ratio(fn, fn + tp),
    }


def run_fold(task, X_by_rep, y, groups, repeat, fold, train, test, seed):
    warnings.filterwarnings('ignore')
    rows = []
    normal_train = train[y[train] == 0]
    if set(groups[train]) & set(groups[test]):
        raise AssertionError('Group leakage in anomaly split.')
    for representation, X in X_by_rep.items():
        scaler = StandardScaler().fit(X[normal_train])
        X_train, X_test = scaler.transform(X[normal_train]), scaler.transform(X[test])
        for method in ('Isolation_Forest', 'One_Class_SVM'):
            detector = make_detector(method, seed).fit(X_train)
            scores = detector.score_samples(X_test)
            threshold = oof_normal_threshold(method, X[normal_train], groups[normal_train], seed)
            for policy, pred in (('model_default_boundary', detector.predict(X_test)),
                                 ('oof_normal_q95', (scores > threshold).astype(int))):
                rows.append(pd.DataFrame({
                    'task': task, 'representation': representation, 'method': method, 'threshold_policy': policy,
                    'repeat': repeat, 'fold': fold, 'index': test, 'group': groups[test],
                    'y_true': y[test], 'y_pred': pred, 'score': scores,
                }))
    combined = X_by_rep['combined_122']
    peak = feature_names('combined_122').index('F_resultant_max')
    train_scores = combined[normal_train, peak]
    threshold = float(np.quantile(train_scores, TARGET_NORMAL_QUANTILE, method='higher'))
    rows.append(pd.DataFrame({
        'task': task, 'representation': 'F_resultant_max_only', 'method': 'Magnitude_Baseline',
        'threshold_policy': 'train_normal_q95', 'repeat': repeat, 'fold': fold, 'index': test,
        'group': groups[test], 'y_true': y[test], 'y_pred': (combined[test, peak] > threshold).astype(int),
        'score': combined[test, peak],
    }))
    return pd.concat(rows, ignore_index=True)


def cluster_bootstrap(df: pd.DataFrame, n_boot: int = 2000, seed: int = 42) -> dict:
    """Group-level percentile intervals over held-out predictions from all repeats."""
    rng = np.random.default_rng(seed)
    by_group = {g: part[['y_true', 'y_pred', 'score']].to_numpy() for g, part in df.groupby('group')}
    keys = list(by_group)
    values = {'fpr': [], 'recall': []}
    for _ in range(n_boot):
        sample = np.concatenate([by_group[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        y, pred = sample[:, 0], sample[:, 1]
        if (y == 0).any():
            values['fpr'].append(pred[y == 0].mean())
        if (y == 1).any():
            values['recall'].append(pred[y == 1].mean())
    return {f'{k}_ci95_{n}': float(np.percentile(v, p)) for k, v in values.items() for n, p in (('low', 2.5), ('high', 97.5))}


def summarise(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ['task', 'representation', 'method', 'threshold_policy']
    for key, part in predictions.groupby(keys):
        per_repeat, fold_aucs = [], []
        for _, rep in part.groupby('repeat'):
            per_repeat.append(binary_metrics(rep.y_true, rep.y_pred))
        for _, f in part.groupby(['repeat', 'fold']):
            if f.y_true.nunique() == 2:
                fold_aucs.append(roc_auc_score(f.y_true, f.score))
        first = part[part.repeat == 0]
        metrics = pd.DataFrame(per_repeat).mean().to_dict()
        rows.append({
            **dict(zip(keys, key)),
            'normal_records': int((first.y_true == 0).sum()), 'failure_records': int((first.y_true == 1).sum()),
            'failure_prevalence': float(first.y_true.mean()), 'repeats': part.repeat.nunique(),
            'outer_folds_scored': len(fold_aucs), **metrics,
            'roc_auc_mean_of_folds': float(np.mean(fold_aucs)), 'roc_auc_sd_of_folds': float(np.std(fold_aucs, ddof=1)),
            'roc_auc_min_fold': float(np.min(fold_aucs)), **cluster_bootstrap(part),
            'prespecified_deployment_config': key[1:] == DEPLOYED,
        })
    return pd.DataFrame(rows)


def reproduce_legacy() -> pd.DataFrame:
    """Re-run the original protocol on the stored features and compare with its report."""
    reported = pd.read_csv(ROOT / 'backups' / 'pre_phase5_20261118' / 'reports' / 'anomaly_detection_summary.csv')
    rows = []
    for task in ('LP1', 'LP4', 'LP5'):
        folder = PROCESSED_DIR / task.lower()
        meta = pd.read_csv(folder / 'metadata.csv')
        X = np.load(folder / 'features_combined.npy')
        y = np.where(meta['label'].values == 'normal', 0, 1)
        groups = meta['group_id'].values
        for method, factory in (('Isolation_Forest', lambda: RobotIsolationForest(contamination=0.05, random_state=42)),
                                ('One_Class_SVM', lambda: RobotOneClassSVM(nu=0.05, kernel='rbf', gamma='scale'))):
            fold = []
            for train, test, _ in LeakageFreeSplitter(5, 42).split(X, y, groups):
                nominal = train[y[train] == 0]
                scaler = StandardScaler().fit(X[nominal])
                model = factory().fit(scaler.transform(X[nominal]))
                pred = model.predict(scaler.transform(X[test]))
                fold.append({**binary_metrics(y[test], pred), 'auc': roc_auc_score(y[test], model.score_samples(scaler.transform(X[test])))})
            f = pd.DataFrame(fold).mean()
            old = reported[(reported.Dataset == task) & (reported.Model == method)].iloc[0]
            rows.append({'task': task, 'method': method, 'reproduced_recall': f.recall, 'reported_recall': old.Mean_Recall,
                         'reproduced_fpr': f.false_positive_rate, 'reported_fpr': old.Mean_FPR,
                         'reproduced_roc_auc': f.auc, 'reported_roc_auc': old.Mean_ROC_AUC,
                         'reproduced_within_0_0001': bool(abs(f.recall - old.Mean_Recall) < 1e-4 and abs(f.false_positive_rate - old.Mean_FPR) < 1e-4 and abs(f.auc - old.Mean_ROC_AUC) < 1e-4)})
    return pd.DataFrame(rows)


def diagnose_ocsvm(seed: int = 42) -> pd.DataFrame:
    """Explain the One-Class SVM false-positive behaviour using normal records only."""
    rows = []
    for task in TASKS:
        data = load_task(task)
        y = (data.labels != NORMAL_LABEL[task]).astype(int)
        groups = data.overlap_groups
        for representation in ('combined_122', 'physics_13'):
            X = extract_features(data.matrices, representation)
            for gamma_factor in (1.0, 0.1, 0.01):
                train_flag, held_flag, sv, nn_train, nn_held = [], [], [], [], []
                for train, test in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups):
                    normal_train, normal_test = train[y[train] == 0], test[y[test] == 0]
                    scaler = StandardScaler().fit(X[normal_train])
                    A, B = scaler.transform(X[normal_train]), scaler.transform(X[normal_test])
                    gamma = gamma_factor / (A.shape[1] * A.var())
                    model = OneClassSVM(nu=0.05, kernel='rbf', gamma=gamma).fit(A)
                    train_flag.append((model.predict(A) == -1).mean())
                    held_flag.append((model.predict(B) == -1).mean())
                    sv.append(len(model.support_) / len(A))
                    d_train = np.linalg.norm(A[:, None] - A[None, :], axis=2)
                    np.fill_diagonal(d_train, np.inf)
                    nn_train.append(np.median(d_train.min(axis=1)))
                    nn_held.append(np.median(np.linalg.norm(B[:, None] - A[None, :], axis=2).min(axis=1)))
                rows.append({'task': task, 'representation': representation, 'n_features': X.shape[1],
                             'gamma_multiplier_of_scale': gamma_factor, 'nu': 0.05,
                             'normal_train_flag_rate': float(np.mean(train_flag)),
                             'heldout_normal_flag_rate': float(np.mean(held_flag)),
                             'support_vector_fraction': float(np.mean(sv)),
                             'median_nn_distance_train_normal': float(np.mean(nn_train)),
                             'median_nn_distance_heldout_normal': float(np.mean(nn_held))})
    return pd.DataFrame(rows)


def plot_results(predictions: pd.DataFrame) -> None:
    configs = [('combined_122', 'Isolation_Forest', 'oof_normal_q95'), ('combined_122', 'One_Class_SVM', 'oof_normal_q95'),
               ('F_resultant_max_only', 'Magnitude_Baseline', 'train_normal_q95')]
    fig, axes = plt.subplots(1, len(TASKS), figsize=(16, 4), sharey=True)
    for ax, task in zip(axes, TASKS):
        for representation, method, policy in configs:
            p = predictions[(predictions.task == task) & (predictions.representation == representation) & (predictions.method == method)
                            & (predictions.threshold_policy == policy) & (predictions.repeat == 0)]
            aucs = [roc_auc_score(f.y_true, f.score) for _, f in p.groupby('fold') if f.y_true.nunique() == 2]
            scores = np.empty(len(p))
            for _, idx in p.groupby('fold').groups.items():
                pos = p.index.get_indexer(idx)
                scores[pos] = p.loc[idx, 'score'].rank(pct=True).to_numpy()
            fpr, tpr, _ = roc_curve(p.y_true, scores)
            ax.plot(fpr, tpr, label=f'{method.replace("_", " ")} (fold AUC {np.mean(aucs):.3f})')
        ax.plot([0, 1], [0, 1], color='0.7', lw=1, ls='--')
        ax.set_title(task); ax.set_xlabel('False positive rate'); ax.legend(fontsize=7, loc='lower right')
    axes[0].set_ylabel('True positive rate')
    fig.suptitle('Held-out anomaly detection ROC (repeat 0, within-fold ranks pooled)')
    fig.tight_layout(); fig.savefig(FIGURES / 'phase5_anomaly_roc_curves.png', dpi=160); plt.close(fig)

    fig, axes = plt.subplots(2, len(TASKS), figsize=(14, 6))
    for row, method in enumerate(('Isolation_Forest', 'One_Class_SVM')):
        for ax, task in zip(axes[row], TASKS):
            p = predictions[(predictions.task == task) & (predictions.representation == 'combined_122') & (predictions.method == method)
                            & (predictions.threshold_policy == 'oof_normal_q95') & (predictions.repeat == 0)]
            cm = confusion_matrix(p.y_true, p.y_pred, labels=[0, 1])
            ax.imshow(cm, cmap='Blues')
            for (i, j), v in np.ndenumerate(cm):
                ax.text(j, i, str(v), ha='center', va='center', color='white' if v > cm.max() / 2 else 'black')
            ax.set_xticks([0, 1], ['Pred normal', 'Pred failure']); ax.set_yticks([0, 1], ['Normal', 'Failure'])
            ax.set_title(f'{task}: {method.replace("_", " ")}', fontsize=10)
    fig.tight_layout(); fig.savefig(FIGURES / 'phase5_anomaly_confusion_matrices.png', dpi=160); plt.close(fig)


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    jobs = []
    for task in TASKS:
        data = load_task(task)
        y = (data.labels != NORMAL_LABEL[task]).astype(int)
        groups = data.overlap_groups
        X_by_rep = {r: extract_features(data.matrices, r) for r in ('combined_122', 'physics_13')}
        for repeat in range(REPEATS):
            splitter = StratifiedGroupKFold(5, shuffle=True, random_state=42 + repeat)
            for fold, (train, test) in enumerate(splitter.split(X_by_rep['combined_122'], y, groups)):
                jobs.append(delayed(run_fold)(task, X_by_rep, y, groups, repeat, fold, train, test, 42))
    predictions = pd.concat(Parallel(n_jobs=6)(jobs), ignore_index=True)
    predictions.to_csv(ARTIFACTS / 'anomaly_heldout_predictions.csv.gz', index=False)
    summarise(predictions).to_csv(ROOT / 'reports' / 'validated_anomaly_results.csv', index=False)
    reproduce_legacy().to_csv(ARTIFACTS / 'anomaly_legacy_reproduction.csv', index=False)
    diagnose_ocsvm().to_csv(ARTIFACTS / 'anomaly_ocsvm_diagnosis.csv', index=False)
    plot_results(predictions)
    print('Anomaly validation complete.')


if __name__ == '__main__':
    main()
