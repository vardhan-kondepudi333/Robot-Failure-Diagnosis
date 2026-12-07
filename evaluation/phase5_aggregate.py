"""Aggregate raw nested CV outputs into the published result tables.

Run:  python -m evaluation.phase5_aggregate
"""
from __future__ import annotations

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from evaluation.nested_cross_validation import ARTIFACTS, classification_metrics
from preprocessing.phase5_dataset import ROOT, TASKS, load_task

REPORTS = ROOT / 'reports'
METRICS = ['accuracy', 'balanced_accuracy', 'precision_macro', 'recall_macro', 'f1_macro', 'f1_weighted']
N_BOOT, SEED = 2000, 42


def load_runs(grouping: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    folder = ARTIFACTS / f'nested_{grouping}'
    folds = pd.concat([pd.read_csv(folder / f'{t}_folds.csv', keep_default_na=False, na_values=['']) for t in TASKS], ignore_index=True)
    predictions = pd.concat([pd.read_csv(folder / f'{t}_predictions.csv.gz', keep_default_na=False, na_values=['']) for t in TASKS], ignore_index=True)
    return folds, predictions


def pooled_by_repeat(predictions: pd.DataFrame, task: str) -> pd.DataFrame:
    classes = load_task(task).classes
    return pd.DataFrame([classification_metrics(p.y_true.to_numpy(str), p.y_pred.to_numpy(str), labels=classes) for _, p in predictions.groupby('repeat')])


def _macro_scores(y, p, n) -> tuple[float, float]:
    cm = np.zeros((n, n)); np.add.at(cm, (y, p), 1)
    support = cm.sum(axis=1); present = support > 0
    tp = np.diag(cm); predicted = cm.sum(axis=0)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros(n), where=(support + predicted) > 0)
    recall = np.divide(tp, support, out=np.zeros(n), where=support > 0)
    return float(f1[present].mean()), float(recall[present].mean())


def bootstrap_interval(predictions: pd.DataFrame, classes: list[str]) -> dict:
    """Group-cluster bootstrap of the repeat-averaged pooled macro F1 and balanced accuracy."""
    rng = np.random.default_rng(SEED)
    code = {c: i for i, c in enumerate(classes)}
    frame = predictions.assign(t=predictions.y_true.map(code), p=predictions.y_pred.map(code))
    repeats = sorted(frame.repeat.unique()); groups = sorted(frame.group.unique())
    lookup = {(r, g): part[['t', 'p']].to_numpy(int) for (r, g), part in frame.groupby(['repeat', 'group'])}
    f1s, bals = [], []
    for _ in range(N_BOOT):
        sample = [groups[i] for i in rng.integers(0, len(groups), len(groups))]
        scores = []
        for r in repeats:
            rows = np.concatenate([lookup[(r, g)] for g in sample])
            scores.append(_macro_scores(rows[:, 0], rows[:, 1], len(classes)))
        f, b = np.mean(scores, axis=0); f1s.append(f); bals.append(b)
    return {'f1_macro_ci95_low': np.percentile(f1s, 2.5), 'f1_macro_ci95_high': np.percentile(f1s, 97.5),
            'balanced_accuracy_ci95_low': np.percentile(bals, 2.5), 'balanced_accuracy_ci95_high': np.percentile(bals, 97.5)}


def main() -> None:
    folds, predictions = load_runs('overlap')
    hash_folds, hash_predictions = load_runs('hash')
    auto = folds[folds.evaluation == 'nested_auto_selected'].copy()
    rename = {m: f'outer_test_{m}' for m in METRICS + ['roc_auc_ovr_macro']}
    keep = ['task', 'grouping', 'repeat', 'outer_fold', 'selected_representation', 'selected_algorithm', 'selected_select_k', 'selected_params',
            'inner_selection_f1_macro', 'inner_selection_balanced_accuracy', 'outer_train_records', 'outer_test_records',
            'outer_train_groups', 'outer_test_groups', 'classes_in_outer_test'] + list(rename)
    auto[keep].rename(columns=rename).to_csv(REPORTS / 'nested_cv_results.csv', index=False)

    summary, comparison, class_rows, selection = [], [], [], []
    fig, axes = plt.subplots(1, len(TASKS), figsize=(20, 4.2))
    for task, ax in zip(TASKS, axes):
        data = load_task(task); classes = data.classes
        p = predictions[(predictions.task == task) & (predictions.family_representation == 'AUTO')]
        f = auto[auto.task == task]
        pooled = pooled_by_repeat(p, task)
        dummy = pooled_by_repeat(predictions[(predictions.task == task) & (predictions.family_algorithm == 'Dummy_Most_Frequent')], task)
        h = hash_folds[(hash_folds.task == task) & (hash_folds.evaluation == 'nested_auto_selected')]
        hp = pooled_by_repeat(hash_predictions[(hash_predictions.task == task) & (hash_predictions.family_representation == 'AUTO')], task)
        row = {'task': task, 'records': len(data.labels), 'independent_groups': len(set(data.overlap_groups)), 'classes': len(classes),
               'outer_folds': len(f), 'repeats': f.repeat.nunique()}
        for m in METRICS:
            row[f'pooled_{m}'] = pooled[m].mean(); row[f'pooled_{m}_sd_across_repeats'] = pooled[m].std(ddof=1)
            row[f'fold_mean_{m}'] = f[m].mean(); row[f'fold_sd_{m}'] = f[m].std(ddof=1)
        row['fold_mean_roc_auc_ovr_macro'] = f.roc_auc_ovr_macro.mean(); row['fold_sd_roc_auc_ovr_macro'] = f.roc_auc_ovr_macro.std(ddof=1)
        row.update(bootstrap_interval(p, classes))
        row.update({'mean_inner_selection_f1_macro': f.inner_selection_f1_macro.mean(),
                    'inner_minus_outer_f1_macro': f.inner_selection_f1_macro.mean() - f.f1_macro.mean(),
                    'baseline_most_frequent_pooled_f1_macro': dummy.f1_macro.mean(), 'baseline_most_frequent_pooled_balanced_accuracy': dummy.balanced_accuracy.mean(),
                    'hash_grouping_pooled_f1_macro': hp.f1_macro.mean(), 'hash_grouping_fold_mean_f1_macro': h.f1_macro.mean(),
                    'hash_minus_overlap_pooled_f1_macro': hp.f1_macro.mean() - pooled.f1_macro.mean()})
        summary.append(row)

        for (rep, alg), part in predictions[predictions.task == task].groupby(['family_representation', 'family_algorithm']):
            fam = folds[(folds.task == task) & (folds.family_representation == rep) & (folds.family_algorithm == alg)]
            m = pooled_by_repeat(part, task)
            comparison.append({'task': task, 'row_type': 'unbiased_auto_selection' if rep == 'AUTO' else 'baseline' if rep == 'none' else 'single_family_descriptive',
                               'representation': rep, 'algorithm': alg, **{f'pooled_{k}': m[k].mean() for k in METRICS},
                               'pooled_f1_macro_sd_across_repeats': m.f1_macro.std(ddof=1), 'fold_mean_roc_auc_ovr_macro': fam.roc_auc_ovr_macro.mean()})

        cm = confusion_matrix(p.y_true, p.y_pred, labels=classes)
        pd.DataFrame(cm, index=classes, columns=classes).rename_axis('true_label').to_csv(ARTIFACTS / f'nested_confusion_{task}.csv')
        norm = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(norm):
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=7, color='white' if v > .55 else 'black')
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha='right', fontsize=7); ax.set_yticks(range(len(classes)), classes, fontsize=7); ax.set_title(f'{task} held-out recall by class')
        for i, c in enumerate(classes):
            tp = cm[i, i]; pred = cm[:, i].sum(); sup = cm[i].sum()
            class_rows.append({'task': task, 'label': c, 'support_per_repeat': sup / f.repeat.nunique(), 'recall': tp / sup, 'precision': tp / pred if pred else np.nan})
        counts = f.groupby(['selected_representation', 'selected_algorithm']).size().rename('outer_folds_selected').reset_index()
        counts.insert(0, 'task', task); counts['share_of_outer_folds'] = counts.outer_folds_selected / len(f)
        selection.append(counts.sort_values('outer_folds_selected', ascending=False))
    fig.tight_layout(); fig.savefig(REPORTS / 'figures' / 'phase5_nested_confusion_matrices.png', dpi=160); plt.close(fig)
    summary = pd.DataFrame(summary)
    summary.to_csv(ARTIFACTS / 'nested_cv_summary.csv', index=False)
    pd.DataFrame(comparison).sort_values(['task', 'row_type', 'pooled_f1_macro'], ascending=[True, False, False]).to_csv(REPORTS / 'final_model_comparison.csv', index=False)
    pd.DataFrame(class_rows).to_csv(ARTIFACTS / 'nested_class_recall.csv', index=False)
    pd.concat(selection).to_csv(ARTIFACTS / 'model_selection_results.csv', index=False)

    legacy = pd.read_csv(ROOT / 'backups' / 'pre_phase5_20261118' / 'reports' / 'model_comparison.csv')
    audit = []
    for row in summary.itertuples():
        best = legacy[legacy.Dataset == row.task].sort_values('Mean_F1_Macro', ascending=False).iloc[0]
        audit.append({'task': row.task, 'legacy_best_config': f'{best.Model} / {best.Feature_Set}', 'legacy_reported_f1_macro': best.Mean_F1_Macro,
                      'nested_hash_grouping_fold_mean_f1_macro': row.hash_grouping_fold_mean_f1_macro,
                      'nested_overlap_grouping_fold_mean_f1_macro': row.fold_mean_f1_macro,
                      'legacy_minus_nested_overlap': best.Mean_F1_Macro - row.fold_mean_f1_macro,
                      'overlap_correction_effect_hash_minus_overlap': row.hash_grouping_fold_mean_f1_macro - row.fold_mean_f1_macro})
    pd.DataFrame(audit).to_csv(REPORTS / 'model_selection_bias_audit.csv', index=False)
    print(summary[['task', 'pooled_f1_macro', 'f1_macro_ci95_low', 'f1_macro_ci95_high', 'pooled_balanced_accuracy', 'pooled_accuracy', 'hash_grouping_pooled_f1_macro', 'baseline_most_frequent_pooled_f1_macro']].round(4).to_string())
    print(pd.DataFrame(audit).round(4).to_string())


if __name__ == '__main__':
    main()
