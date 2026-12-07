"""Global explainability for the final pipelines.

Permutation importance is measured on held-out group folds, with the selected configuration
refitted on each training fold. Importance reflects model dependence or association. It does
not establish that a feature causes a failure.

Run:  python -m explainable_ai.phase5_explainability
"""
from __future__ import annotations

import json
import os
import warnings

os.environ.setdefault('OMP_NUM_THREADS', '1')

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

from evaluation.nested_cross_validation import grouped_splits
from explainable_ai.local_explanation import occlusion_explanation
from feature_engineering.corrected_features import extract_features
from models.model_selection import build_pipeline, fit_pipeline
from preprocessing.phase5_dataset import NORMAL_LABEL, ROOT, TASKS, load_task

OUT = ROOT / 'reports' / 'phase5_artifacts' / 'explainability'
FIGURES = ROOT / 'reports' / 'figures'
N_REPEATS, SEED = 20, 42


def _permutation_fold(candidate, X, y, train, test, classes, fold):
    warnings.filterwarnings('ignore')
    rng = np.random.default_rng(SEED + fold)
    pipe = fit_pipeline(build_pipeline(candidate, SEED), X[train], y[train])
    labels = sorted(set(y[test].tolist()))
    base = f1_score(y[test], pipe.predict(X[test]), labels=labels, average='macro', zero_division=0)
    drops = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        scores = []
        for _ in range(N_REPEATS):
            shuffled = X[test].copy()
            shuffled[:, j] = rng.permutation(shuffled[:, j])
            scores.append(f1_score(y[test], pipe.predict(shuffled), labels=labels, average='macro', zero_division=0))
        drops[j] = base - np.mean(scores)
    return drops


def tree_importance(bundle) -> tuple[np.ndarray | None, str]:
    pipe = bundle['pipeline']; clf = pipe.named_steps['clf']
    if not hasattr(clf, 'feature_importances_'):
        return None, f'NOT EVALUATED: {type(clf).__name__} has no impurity-based importance.'
    full = np.zeros(len(bundle['feature_names']))
    kept = np.flatnonzero(pipe.named_steps['variance'].get_support())
    if 'select' in pipe.named_steps:
        kept = kept[pipe.named_steps['select'].get_support()]
    full[kept] = clf.feature_importances_
    return full, 'Evaluated on the final fitted model.'


def shap_importance(bundle, X) -> tuple[np.ndarray | None, str]:
    pipe = bundle['pipeline']; clf = pipe.named_steps['clf']
    if type(clf).__name__ not in ('RandomForestClassifier', 'ExtraTreesClassifier', 'DecisionTreeClassifier'):
        return None, f'NOT EVALUATED: TreeSHAP is not applied to {type(clf).__name__} in this project.'
    try:
        import shap
        kept = np.flatnonzero(pipe.named_steps['variance'].get_support())
        if 'select' in pipe.named_steps:
            kept = kept[pipe.named_steps['select'].get_support()]
        values = shap.TreeExplainer(clf).shap_values(pipe[:-1].transform(X))
        array = np.stack(values, axis=2) if isinstance(values, list) else np.asarray(values)
        mean_abs = np.abs(array).mean(axis=(0, 2)) if array.ndim == 3 else np.abs(array).mean(axis=0)
        full = np.zeros(len(bundle['feature_names'])); full[kept] = mean_abs
        return full, 'TreeSHAP on training records of the final model (descriptive).'
    except Exception as exc:
        return None, f'NOT EVALUATED: SHAP failed with {type(exc).__name__}: {exc}'


def class_comparison(X, y, names, normal_label, top) -> pd.DataFrame:
    normal = X[y == normal_label]
    sd = normal.std(axis=0, ddof=1); sd[sd == 0] = 1.0
    rows = []
    for label in sorted(set(y.tolist())):
        for name in top:
            j = names.index(name)
            rows.append({'label': label, 'feature': name, 'class_mean': X[y == label, j].mean(),
                         'standardised_difference_from_normal': (X[y == label, j].mean() - normal[:, j].mean()) / sd[j]})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_bar, axes = plt.subplots(1, len(TASKS), figsize=(20, 5))
    fig_heat, heat_axes = plt.subplots(1, len(TASKS), figsize=(22, 6))
    status, examples = [], {}
    for task, ax, hx in zip(TASKS, axes, heat_axes):
        bundle = joblib.load(ROOT / 'models' / 'saved' / 'phase5' / f'{task.lower()}_final_bundle.joblib')
        data = load_task(task)
        X = extract_features(data.matrices, bundle['representation']); y = data.labels; names = bundle['feature_names']
        splits = grouped_splits(y, data.overlap_groups, 5, SEED)
        drops = np.array(Parallel(n_jobs=5)(delayed(_permutation_fold)(bundle['candidate'], X, y, tr, te, data.classes, i)
                                            for i, (tr, te) in enumerate(splits)))
        tree, tree_note = tree_importance(bundle)
        shap_values, shap_note = shap_importance(bundle, X)
        table = pd.DataFrame({'task': task, 'feature': names, 'heldout_permutation_drop_in_macro_f1_mean': drops.mean(axis=0),
                              'heldout_permutation_drop_sd_across_folds': drops.std(axis=0, ddof=1),
                              'tree_impurity_importance': tree if tree is not None else np.nan,
                              'mean_abs_shap': shap_values if shap_values is not None else np.nan})
        table = table.sort_values('heldout_permutation_drop_in_macro_f1_mean', ascending=False).reset_index(drop=True)
        table.to_csv(OUT / f'{task.lower()}_feature_importance.csv', index=False)
        top = table.head(10)
        ax.barh(top.feature[::-1], top.heldout_permutation_drop_in_macro_f1_mean[::-1], xerr=top.heldout_permutation_drop_sd_across_folds[::-1], color='#3b6ea5')
        ax.set_title(f'{task}: {bundle["candidate"].algorithm.replace("_", " ")}', fontsize=10); ax.tick_params(labelsize=7); ax.set_xlabel('Drop in held-out macro F1', fontsize=8)
        comparison = class_comparison(X, y, names, NORMAL_LABEL[task], table.feature.head(10).tolist())
        comparison.insert(0, 'task', task)
        comparison.to_csv(OUT / f'{task.lower()}_class_feature_comparison.csv', index=False)
        pivot = comparison.pivot(index='feature', columns='label', values='standardised_difference_from_normal').loc[table.feature.head(10)]
        limit = max(1.0, np.nanpercentile(np.abs(pivot.values), 95))
        hx.imshow(pivot.values, cmap='RdBu_r', vmin=-limit, vmax=limit, aspect='auto')
        hx.set_xticks(range(pivot.shape[1]), pivot.columns, rotation=45, ha='right', fontsize=7); hx.set_yticks(range(pivot.shape[0]), pivot.index, fontsize=7); hx.set_title(task)
        scorer = bundle['confidence_model'] or bundle['pipeline']
        index = int(np.flatnonzero(y != NORMAL_LABEL[task])[0])
        predicted = str(bundle['pipeline'].predict(X[[index]])[0])
        examples[task] = {'record_id': data.record_ids[index], 'true_label': y[index], 'predicted_label': predicted,
                          'note': 'Illustrative only: this record was used to fit the final model.',
                          'explanation': occlusion_explanation(scorer.predict_proba, X[index], names, bundle['normal_feature_median'], [str(c) for c in scorer.classes_].index(predicted))}
        status.append({'task': task, 'algorithm': bundle['candidate'].algorithm, 'representation': bundle['representation'],
                       'heldout_permutation_importance': 'Evaluated on 5 held-out group folds', 'tree_importance': tree_note, 'shap': shap_note,
                       'top_feature': table.feature.iloc[0], 'top_feature_drop': table.heldout_permutation_drop_in_macro_f1_mean.iloc[0]})
        print(task, 'explainability complete', flush=True)
    fig_bar.tight_layout(); fig_bar.savefig(FIGURES / 'phase5_global_feature_importance.png', dpi=150); plt.close(fig_bar)
    fig_heat.tight_layout(); fig_heat.savefig(FIGURES / 'phase5_class_feature_comparison.png', dpi=150); plt.close(fig_heat)
    pd.DataFrame(status).to_csv(OUT / 'explainability_status.csv', index=False)
    (OUT / 'local_explanation_examples.json').write_text(json.dumps(examples, indent=2))


if __name__ == '__main__':
    main()
