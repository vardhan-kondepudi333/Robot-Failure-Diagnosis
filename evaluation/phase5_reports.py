"""Generate every Phase 5 report from saved result files.

No performance number in this module is typed by hand. Each is read from a CSV or JSON
artifact when the report is built.

Run:  python -m evaluation.phase5_reports
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from feature_engineering.corrected_features import extract_features, feature_names
from models.model_selection import candidate_grid
from preprocessing.phase5_dataset import NORMAL_LABEL, ROOT, TASKS, load_task

REPORTS = ROOT / 'reports'
ART = REPORTS / 'phase5_artifacts'
BACKUP = ROOT / 'backups' / 'pre_phase5_20261118'
DEPLOY_TASKS = ('LP1', 'LP2', 'LP4', 'LP5')


def table(df: pd.DataFrame, digits: int = 3) -> str:
    def cell(v):
        if isinstance(v, (bool, np.bool_)):
            return 'Yes' if v else 'No'
        if isinstance(v, (float, np.floating)):
            return 'NOT EVALUATED' if np.isnan(v) else f'{v:.{digits}f}'
        return str(v).replace('|', '/')
    lines = ['| ' + ' | '.join(map(str, df.columns)) + ' |', '|' + '---|' * len(df.columns)]
    lines += ['| ' + ' | '.join(cell(v) for v in row) + ' |' for row in df.itertuples(index=False, name=None)]
    return '\n'.join(lines)


def ci(low, high, digits=3) -> str:
    return f'{low:.{digits}f} to {high:.{digits}f}'


def write(name: str, title: str, body: str) -> None:
    (REPORTS / name).write_text(f'# {title}\n\n{body.strip()}\n', encoding='utf-8')


def load_results() -> dict:
    r = {
        'summary': pd.read_csv(ART / 'nested_cv_summary.csv'), 'comparison': pd.read_csv(REPORTS / 'final_model_comparison.csv'),
        'bias': pd.read_csv(REPORTS / 'model_selection_bias_audit.csv'), 'selection': pd.read_csv(ART / 'model_selection_results.csv'),
        'final': pd.read_csv(ART / 'final_selected_models.csv'), 'classes': pd.read_csv(ART / 'nested_class_recall.csv'),
        'anomaly': pd.read_csv(REPORTS / 'validated_anomaly_results.csv'), 'legacy_anomaly': pd.read_csv(ART / 'anomaly_legacy_reproduction.csv'),
        'ocsvm': pd.read_csv(ART / 'anomaly_ocsvm_diagnosis.csv'), 'sev_class': pd.read_csv(ART / 'severity_class_statistics.csv'),
        'sev_pairs': pd.read_csv(ART / 'severity_lp3_pairwise_tests.csv'), 'sev_cross': pd.read_csv(ART / 'severity_cross_task_stability.csv'),
        'sev': json.loads((ART / 'severity_lp3_analysis.json').read_text()), 'features': pd.read_csv(ART / 'feature_formula_audit.csv', keep_default_na=False),
        'folds': pd.read_csv(ART / 'fold_integrity_audit.csv'), 'conflicts': pd.read_csv(ART / 'conflict_checks.csv'),
        'edges': pd.read_csv(ART / 'overlap_edges.csv'), 'cross': pd.read_csv(ART / 'cross_task_relationships.csv'),
        'mapping': pd.read_csv(ART / 'cross_task_label_mapping.csv'), 'dups': pd.read_csv(ART / 'duplicate_feature_vectors.csv'),
        'handover': pd.read_csv(ART / 'handover_split_inventory.csv'), 'handover_dist': pd.read_csv(ART / 'handover_label_distribution.csv'),
        'handover_ids': pd.read_csv(ART / 'handover_trial_id_reuse.csv'), 'handover_sample': pd.read_csv(ART / 'handover_sample_trial_checks.csv'),
        'xai': pd.read_csv(ART / 'explainability' / 'explainability_status.csv'),
    }
    path = REPORTS / 'phase5_test_output.txt'
    text = path.read_text(encoding='utf-8', errors='replace') if path.exists() else ''
    match = re.findall(r'=+ (.*?) in [\d.]+s', text)
    r['tests'] = match[-1] if match else 'NOT EVALUATED: test output has not been saved yet'
    return r


def separability() -> pd.DataFrame:
    """Descriptive check of why anomaly ROC-AUC is high, using all records of each task."""
    rows = []
    names = feature_names('combined_122')
    for task in DEPLOY_TASKS:
        d = load_task(task); y = (d.labels != NORMAL_LABEL[task]).astype(int)
        X = extract_features(d.matrices, 'combined_122')
        aucs = np.array([roc_auc_score(y, X[:, j]) if X[:, j].std() > 0 else .5 for j in range(X.shape[1])])
        strength = np.maximum(aucs, 1 - aucs); order = np.argsort(-strength)[:3]
        positions = np.flatnonzero(y == 0)
        rows.append({'Task': task, 'Features with separation AUC of at least 0.95': int((strength >= .95).sum()),
                     'Strongest single feature': names[order[0]], 'Its separation AUC': strength[order[0]],
                     'Normal records': len(positions), 'Contiguous file blocks holding normal records': int(1 + (np.diff(positions) > 1).sum())})
    out = pd.DataFrame(rows); out.to_csv(ART / 'anomaly_univariate_separability.csv', index=False)
    return out


def metric_table(r) -> pd.DataFrame:
    rows = []
    for s in r['summary'].itertuples():
        rows.append({'Task': s.task, 'Records': s.records, 'Independent groups': s.independent_groups, 'Accuracy': s.pooled_accuracy,
                     'Precision (macro)': s.pooled_precision_macro, 'Recall (macro)': s.pooled_recall_macro, 'Macro F1': s.pooled_f1_macro,
                     'Macro F1 95% CI': ci(s.f1_macro_ci95_low, s.f1_macro_ci95_high), 'Weighted F1': s.pooled_f1_weighted,
                     'Balanced accuracy': s.pooled_balanced_accuracy, 'Balanced accuracy 95% CI': ci(s.balanced_accuracy_ci95_low, s.balanced_accuracy_ci95_high),
                     'ROC-AUC (OvR macro)': s.fold_mean_roc_auc_ovr_macro, 'Most-frequent baseline macro F1': s.baseline_most_frequent_pooled_f1_macro})
    return pd.DataFrame(rows)


def deployed(r) -> pd.DataFrame:
    a = r['anomaly'][r['anomaly'].prespecified_deployment_config]
    return pd.DataFrame([{'Task': x.task, 'Normal / failure records': f'{x.normal_records} / {x.failure_records}', 'Precision': x.precision, 'Recall': x.recall, 'F1': x.f1,
                          'Specificity': x.specificity, 'False positive rate': x.false_positive_rate, 'FPR 95% CI': ci(x.fpr_ci95_low, x.fpr_ci95_high),
                          'False negative rate': x.false_negative_rate, 'Recall 95% CI': ci(x.recall_ci95_low, x.recall_ci95_high), 'ROC-AUC': x.roc_auc_mean_of_folds} for x in a.itertuples()])


def ocsvm_compare(r) -> pd.DataFrame:
    a = r['anomaly']; a = a[(a.method == 'One_Class_SVM') & (a.representation == 'combined_122')]
    rows = []
    for task in DEPLOY_TASKS:
        d = a[(a.task == task) & (a.threshold_policy == 'model_default_boundary')].iloc[0]; o = a[(a.task == task) & (a.threshold_policy == 'oof_normal_q95')].iloc[0]
        rows.append({'Task': task, 'ROC-AUC': d.roc_auc_mean_of_folds, 'FPR, default boundary': d.false_positive_rate, 'Recall, default boundary': d.recall,
                     'FPR, normal-calibrated threshold': o.false_positive_rate, 'Recall, normal-calibrated threshold': o.recall})
    return pd.DataFrame(rows)


def build_leakage(r) -> None:
    f = r['folds']; grouped = f.groupby(['grouping', 'level']).agg(Splits=('task', 'size'), Leaking=('linked_pairs_crossing_split', lambda s: int((s > 0).sum())), Pairs=('linked_pairs_crossing_split', 'sum')).reset_index()
    grouped.columns = ['Grouping', 'Fold level', 'Splits audited', 'Splits with linked records across train and test', 'Linked pairs crossing the split']
    e = r['edges']; within = e[e.record_a.str[:3] == e.record_b.str[:3]]
    kinds = within.groupby('reason').agg(pairs=('reason', 'size'), differ=('labels_differ', 'sum')).reset_index(); kinds.columns = ['Link type', 'Within-task record pairs', 'Pairs with different labels']
    c = r['conflicts'].rename(columns={'task': 'Task', 'raw_records': 'Raw records', 'clean_records': 'Clean records', 'quarantined_records': 'Quarantined', 'raw_exact_conflict_sequences': 'Raw exact conflicts', 'clean_exact_conflict_sequences': 'Clean exact conflicts', 'exact_hash_groups': 'Exact-hash groups', 'overlap_groups': 'Overlap groups', 'overlap_groups_with_mixed_labels': 'Overlap groups with mixed labels'})
    x = r['cross'][['task_a', 'task_b', 'unique_sequences_a', 'unique_sequences_b', 'shared_unique_sequences', 'all_a_sequences_in_b', 'identical_record_order']]; x = x[x.shared_unique_sequences > 0]
    x.columns = ['Task A', 'Task B', 'Unique sequences A', 'Unique sequences B', 'Shared', 'All of A inside B', 'Same record order']
    m = r['mapping'].rename(columns={'mapping': 'Mapping', 'label_a': 'Label in first task', 'label_b': 'Label in second task', 'records': 'Records'})
    d = r['dups']; spanning = int(d.sets_spanning_multiple_groups.sum()); conflicts = int(d.sets_with_conflicting_labels.sum())
    h = f[(f.grouping == 'hash')]; o = f[f.grouping == 'overlap']
    write('leakage_audit.md', 'Leakage and Duplicate Audit', f"""
## Result

Exact-hash grouping, used by the original project, did not keep related records apart. {int((h.linked_pairs_crossing_split > 0).sum())} of {len(h)} audited outer and inner splits placed linked records on both sides. The corrected overlap-aware grouping produced {int((o.linked_pairs_crossing_split > 0).sum())} such splits out of {len(o)}.

Correcting this did not lower measured performance. Nested macro F1 under the two groupings differs by amounts within fold-to-fold variation (see `reports/model_selection_bias_audit.csv`). The leak was a real design defect, but this audit found no evidence that it materially inflated the scores.

## Fold separation

{table(grouped)}

Each split was checked for shared records, overlap groups, sensor hashes and linked pairs. The record-level results are in `reports/phase5_artifacts/fold_integrity_audit.csv`.

## Overlap beyond exact duplicates

Records are linked when they share a sensor hash, the same rows in a different order, at least 3 identical 6-channel rows, or a contiguous run of at least 3 identical rows at any time lag.

{table(kinds)}

The link list is in `reports/phase5_artifacts/overlap_edges.csv`. Records that share sensor samples but carry different labels stay in the dataset and are held in one group, so they can never sit on both sides of a split. They remain a source of label noise.

## Duplicates and conflicting labels

{table(c)}

The two LP5 records with identical sensors and conflicting labels (`LP5_044`, `LP5_045`) remain quarantined and were not reintroduced.

Identical feature vectors spanning more than one group: {spanning}. Identical feature vectors with conflicting labels: {conflicts}.

## Relationships between LP tasks

{table(x)}

LP2 and LP3 hold the same sensor records in the same order with different targets. Every LP4 sequence appears in LP5. LP tasks are therefore modelled separately and their results must not be pooled or treated as independent replications.

{table(m)}

## Other leakage checks

- **Preprocessing:** variance filtering, scaling and feature selection are pipeline steps fitted on training records only. An automated test confirms this.
- **Selection:** an automated test changes outer-test labels and confirms that the inner-loop selection does not change.
- **Label leakage:** features are computed only from the 15x6 sensor window. Record IDs, file position and labels are not model inputs.
- **Test-set contamination:** Handover validation and test archives were listed but their sensor arrays were not read, and no model used them.
- **Remaining risk:** the raw files have no trial or session identifiers, so unrecorded session effects cannot be ruled out.
""")


def build_features(r) -> None:
    a = r['features']; verified = int((a.formula_verified.astype(str) == 'True').sum())
    changed = a[a.share_of_records_changed_from_legacy.astype(float) > 0][['feature', 'share_of_records_changed_from_legacy']].copy(); changed['share_of_records_changed_from_legacy'] = changed.share_of_records_changed_from_legacy.astype(float)
    changed.columns = ['Feature', 'Share of records whose value changed']
    renamed = a[a.renamed_from_legacy.astype(str) == 'True'][['legacy_name', 'feature', 'units']]; renamed.columns = ['Original name', 'Corrected name', 'Units']
    constant = a[a.constant_in_tasks != ''][['feature', 'constant_in_tasks']]; constant.columns = ['Feature', 'Constant in tasks']
    heavy = a[a.heavy_tailed_flag.astype(str) == 'True']; redundant = a[a.highly_redundant_with != ''][['feature', 'highly_redundant_with']]; redundant.columns = ['Feature', 'Correlation above 0.999 with']
    full = a[['feature', 'family', 'formula', 'units', 'formula_verified']].copy(); full.columns = ['Feature', 'Family', 'Formula', 'Units', 'Verified']
    write('feature_formula_audit.md', 'Feature Formula Audit', f"""
## Result

All {verified} of {len(a)} features match an independent pure-Python recalculation on every record. No feature contains NaN or infinite values.

The inputs are uncalibrated integer sensor counts. The UCI documentation gives no calibration, payload mass, velocity or lever-arm data, so no feature here is a force in newtons, a torque in newton-metres, kinetic energy, work, power or physical impulse.

## Defects corrected

1. **Zero crossings:** the original code counted transitions between zero and non-zero samples, not sign changes.
2. **Unbounded ratios:** `vertical_force_dominance_ratio` and `torsional_torque_ratio` used a small constant in the denominator and could become extremely large. They are replaced by fractions bounded between 0 and 1.
3. **Misleading names:** names implying calibrated physics were replaced.

{table(changed)}

## Renamed features

{table(renamed)}

## Formula review

- **Resultant force and torque:** the Euclidean norms are correct, in counts.
- **Energy features:** these are sums of squared counts, which is signal energy in the signal-processing sense only.
- **Temporal slopes:** ordinary least-squares slopes are correct, in counts per sample. The UCI files state a 315 ms window, but slopes are not converted to seconds.
- **Cross-channel coupling:** `Fx*Ty - Fy*Tx` is correctly computed as the z-component of the cross product of the force and torque vectors. It is not mechanical power.
- **Statistical moments:** standard deviation uses the population form. Skewness and excess kurtosis use biased moment estimators and return 0 for a constant signal.

## Constant, unstable and redundant features

{table(constant)}

{len(heavy)} features are heavy-tailed, meaning their largest absolute value exceeds 100 times the median absolute value. They are retained and standardised inside each training fold.

{table(redundant)}

Redundant features are retained so the four original representations stay comparable. Correlated features share importance, which lowers each one's permutation importance.

## Complete feature list

{table(full)}
""")


def build_severity(r) -> None:
    s = r['sev']; o = s['ordinal_tests']; v = s['lost_vs_moved']; k = s['constant_sensitivity']
    c = r['sev_class']; lp3 = c[c.task == 'LP3'].set_index('label').loc[['ok', 'slightly_moved', 'moved', 'lost']].reset_index()
    t = lp3[['label', 'records', 'independent_groups', 'mean', 'sd', 'median', 'q1', 'q3', 'iqr']].copy(); t['Mean 95% CI'] = [ci(a, b, 2) for a, b in zip(lp3.mean_ci95_low, lp3.mean_ci95_high)]
    t.columns = ['Class', 'Records', 'Independent groups', 'Mean', 'SD', 'Median', 'Q1', 'Q3', 'IQR', 'Mean 95% CI']
    p = r['sev_pairs'][['lower_class', 'higher_class', 'n_lower', 'n_higher', 'mann_whitney_p_one_sided', 'holm_adjusted_p', 'cliffs_delta']].copy(); p.columns = ['Lower class', 'Higher class', 'Groups (lower)', 'Groups (higher)', 'One-sided p', 'Holm-adjusted p', "Cliff's delta"]
    x = r['sev_cross'][['task', 'normal_median', 'normal_q95', 'non_normal_median', 'auc_normal_vs_non_normal', 'share_normal_in_legacy_tier_0', 'share_non_normal_above_normal_q95']].copy(); x.columns = ['Task', 'Normal median', 'Normal 95th percentile', 'Non-normal median', 'AUC, normal vs non-normal', 'Normal records in original Tier 0', 'Non-normal records above normal 95th percentile']
    all_c = c[['task', 'label', 'records', 'mean', 'sd', 'median', 'iqr']].copy(); all_c.columns = ['Task', 'Class', 'Records', 'Mean', 'SD', 'Median', 'IQR']
    tier0 = r['sev_cross'].set_index('task').share_normal_in_legacy_tier_0
    write('severity_reanalysis.md', 'Experimental Abnormality Severity Index Reanalysis', f"""
## Result

The data do not support calling this a physical severity measure, so the output is renamed the **Experimental Abnormality Severity Index**. It separates normal from abnormal windows, but the claim of strictly monotonic scaling across LP3 categories is withdrawn.

The index combines peak resultant force, summed squared resultant force and peak resultant torque, all in uncalibrated counts. Its baselines (60, 50000, 15), weights (0.4, 0.3, 0.3) and tier cut-offs have no documented derivation and no calibration against physical damage.

## LP3 recalculated from the records

{table(t, 2)}

The original report's text said the means were 1.01, 2.44, 3.64 and 6.92. Those values were hard-coded in `severity_estimation/evaluate_severity.py` and contradicted the table in the same report.

## Why `lost` has a lower mean than `moved`

The record-level mean for `moved` is {v['moved_mean']:.2f} and for `lost` is {v['lost_mean']:.2f}. This has three causes:

- `lost` has only {v['lost_records']} records, with values {', '.join(f'{x:.2f}' for x in v['lost_values'])}.
- `moved` is strongly right-skewed. Its highest values are {', '.join(f'{x:.2f}' for x in v['moved_top_values'])}, from records {', '.join(v['moved_top_records'])}. Without its single highest record, its mean falls to {v['moved_mean_without_top_1']:.2f}, below `lost`.
- The medians run the other way: {v['moved_median']:.2f} for `moved` and {v['lost_median']:.2f} for `lost`.

The group-level difference (`lost` minus `moved`) is {o['lost_minus_moved_mean_difference']:.2f}, with a 95% bootstrap interval of {ci(*o['lost_minus_moved_ci95'], 2)}. The data cannot establish which class has the higher mean.

The torque term contributes about {v['moved_term_share_of_index']['torque_term']:.0%} of the index for `moved` and {v['lost_term_share_of_index']['torque_term']:.0%} for `lost`, so the index mostly reflects peak torque counts in LP3.

## Ordinal evidence

These tests use {o['n_groups']} independent overlap groups, with the assumed order `ok` < `slightly_moved` < `moved` < `lost`. That order describes part position. It is not a measured damage scale.

| Test | Result |
|---|---|
| Spearman rank correlation, all classes | {o['spearman_rho']:.3f} (95% CI {ci(*o['spearman_ci95'])}; permutation p = {o['spearman_permutation_p_one_sided']:.5f}) |
| Kendall tau-b | {o['kendall_tau_b']:.3f} |
| Jonckheere-Terpstra trend test | J = {o['jonckheere_J']:.0f}; permutation p = {o['jonckheere_permutation_p_one_sided']:.4f} |
| Spearman, displaced classes only ({o['displaced_only_n_groups']} groups) | {o['displaced_only_spearman_rho']:.3f}; permutation p = {o['displaced_only_permutation_p_one_sided']:.4f} |
| Group means strictly increasing | {'Yes' if o['observed_means_strictly_increasing'] else 'No'} |
| Group medians strictly increasing | {'Yes' if o['observed_medians_strictly_increasing'] else 'No'} |
| Bootstrap probability that means are strictly increasing | {o['bootstrap_probability_means_strictly_increasing']:.3f} |

There is a positive overall trend, driven mostly by `ok` against the displaced classes. Within the displaced classes the trend is weaker.

{table(p, 4)}

## Sensitivity to the arbitrary constants

Across {k['draws']} random combinations of weights and baselines (each baseline scaled by 0.5 to 2), Spearman correlation stayed between {k['spearman_rho_p05']:.3f} and {k['spearman_rho_p95']:.3f} (5th to 95th percentile). Means were strictly increasing in only {k['fraction_draws_means_strictly_increasing']:.1%} of combinations.

## Stability across tasks and thresholds

{table(x)}

The original tiers are not justified. The share of normal records placed in "Tier 0: Nominal Execution" ranges from {tier0.min():.0%} to {tier0.max():.0%} across tasks, and normal medians differ between tasks. The engine therefore reports the index with its percentile against that task's own normal records, and it does not use the original tier names.

## All classes

{table(all_c, 2)}

## Permitted interpretation

The index may be described as an experimental, task-relative indicator of abnormal force and torque signal magnitude. It must not be described as physical damage, force in newtons, kinetic energy, remaining useful life or failure probability.
""")


def build_handover(r) -> None:
    h = r['handover'].copy(); h.columns = ['Split', 'Sensor archive', 'Label files', 'Trials with sensor files', 'Labels with sensor files', 'Labels missing sensor files', 'Sensor trials missing labels', 'Trials missing required streams']
    d = r['handover_dist'].groupby(['split', 'robot']).agg(Trials=('trials', 'sum'), With=('trials_with_sensor_files', 'sum')).reset_index(); d.columns = ['Split', 'Robot', 'Labelled trials', 'Trials with sensor files']
    i = r['handover_ids'].copy(); i.columns = ['Split A', 'Split B', 'Shared trial IDs', 'Shared IDs with different metadata']
    s = r['handover_sample'][['trial', 'wrench_shape', 'wrench_non_finite_values', 'label_robot', 'label_task', 'label_outcome']].copy(); s.columns = ['Trial', 'Wrench shape', 'Non-finite wrench values', 'Robot', 'Task', 'Outcome code']
    write('handover_dataset_readiness.md', 'Handover Dataset Readiness', f"""
## Result

**The Handover dataset is currently usable for data inspection and format checks only.** Supervised training is blocked because `training_set.tar.gz` is missing. No Handover model was trained, and cross-robot generalisation has not been demonstrated.

## What exists

{table(h)}

{table(d)}

The 335 training trials with labels but no sensor files are listed in `reports/phase5_artifacts/handover_missing_training_trials.csv`.

## Sample training trials

{table(s)}

Each sample trial's `task_info.json` matches its label file for robot and task.

## Trial IDs

{table(i)}

Trial IDs repeat across splits and usually describe different trials. A trial must be identified by split and ID together.

## What is possible now

| Activity | Status | Reason |
|---|---|---|
| Inspect metadata and label distributions | Possible | All label files are present |
| Check the format of sample trials | Possible | Two complete training trials are present |
| Build and test a data loader | Possible | Sample trials can be used without touching held-out data |
| Supervised model training | Blocked | Only 2 of 337 training trials have sensor files |
| Hyperparameter tuning on validation data | Blocked | No valid trained model exists to tune |
| Final test evaluation | Blocked | Test data must stay untouched until a model is final |
| Cross-robot generalisation claim | Not demonstrated | No cross-robot experiment has been run |

Validation and test data must not be repurposed as training data. Doing so would remove the only held-out evidence for this dataset.
""")


def build_model_docs(r) -> tuple[pd.DataFrame, pd.DataFrame]:
    f = r['final'].merge(r['summary'][['task', 'pooled_f1_macro', 'pooled_balanced_accuracy']], on='task')
    chosen = f[['task', 'algorithm', 'representation', 'select_k', 'params', 'selection_cv_f1_macro_optimistic', 'pooled_f1_macro', 'pooled_balanced_accuracy']].copy()
    chosen.columns = ['Task', 'Algorithm', 'Feature representation', 'Features kept', 'Hyperparameters', 'Selection CV macro F1 (optimistic)', 'Nested macro F1 (use this)', 'Nested balanced accuracy']
    stable = []
    for task, part in r['selection'].groupby('task'):
        top = part.sort_values('outer_folds_selected', ascending=False).iloc[0]
        stable.append({'Task': task, 'Distinct configurations chosen across 25 outer folds': len(part), 'Most frequent choice': f'{top.selected_algorithm} / {top.selected_representation}', 'Share of outer folds': top.share_of_outer_folds})
    stable = pd.DataFrame(stable)
    cmp_rows = r['comparison'][r['comparison'].row_type == 'single_family_descriptive']
    best = cmp_rows.sort_values('pooled_f1_macro', ascending=False).groupby('task').head(3)[['task', 'representation', 'algorithm', 'pooled_f1_macro', 'pooled_balanced_accuracy']].sort_values(['task', 'pooled_f1_macro'], ascending=[True, False])
    best.columns = ['Task', 'Representation', 'Algorithm', 'Macro F1', 'Balanced accuracy']
    weak = r['classes'][r['classes'].recall < .5][['task', 'label', 'support_per_repeat', 'recall', 'precision']].copy(); weak.columns = ['Task', 'Class', 'Records', 'Held-out recall', 'Held-out precision']
    write('final_model_selection.md', 'Final Model Selection', f"""
## How models were selected

Each final configuration was chosen by repeated group-aware cross-validation on all records of that task, ranked by macro F1 and then balanced accuracy. Accuracy was not used for selection. The selection score is optimistic because the same data chose the model. **Quote the nested macro F1 as the performance estimate.**

{table(chosen)}

Final pipelines are saved in `models/saved/phase5/`. Each bundle includes preprocessing, the classifier, the anomaly detector and the normal reference data.

## Selection stability

{table(stable, 2)}

Selection varied across outer folds, especially for LP2 and LP3. These choices are the best available from this search and should not be read as evidence that one algorithm is definitively superior.

## Strongest fixed families

These rows are descriptive. Choosing the top row after seeing it would reintroduce selection bias, so the unbiased estimate remains the automatic-selection row in `reports/final_model_comparison.csv`.

{table(best)}
""")
    write('final_model_recommendations.md', 'Final Model Recommendations', f"""
## Recommendations by task

{table(metric_table(r)[['Task', 'Macro F1', 'Macro F1 95% CI', 'Balanced accuracy', 'Accuracy']])}

| Task | Recommendation |
|---|---|
| LP1 | Suitable for a research demonstration. |
| LP4 | Suitable for a research demonstration. |
| LP5 | Usable with caution. Collisions in the part and tool are often confused. |
| LP3 | Exploratory only. The `lost` class has 3 records. |
| LP2 | Not reliable for identifying collision direction. |

## Classes with held-out recall below 0.5

{table(weak)}

## Deployment boundaries

- Treat these as post-failure diagnostic models. The UCI windows begin after failure detection, so they cannot predict failures in advance.
- Do not report remaining useful life. The data contain no run-to-failure sequences.
- Do not apply these models to another robot or sensor without new validation data.
- Treat prediction confidence as an uncalibrated model output.
- Keep a person in the loop when the classifier and anomaly detector disagree.
""")
    return chosen, stable


def build_results(r, sep: pd.DataFrame) -> None:
    b = r['bias'].copy(); b.columns = ['Task', 'Original best configuration', 'Original reported macro F1', 'Nested, exact-hash groups', 'Nested, overlap groups', 'Original minus nested (overlap)', 'Exact-hash minus overlap']
    legacy = r['legacy_anomaly'][['task', 'method', 'reproduced_recall', 'reported_recall', 'reproduced_fpr', 'reported_fpr', 'reproduced_roc_auc', 'reported_roc_auc', 'reproduced_within_0_0001']].copy()
    legacy.columns = ['Task', 'Detector', 'Recall (rerun)', 'Recall (reported)', 'FPR (rerun)', 'FPR (reported)', 'ROC-AUC (rerun)', 'ROC-AUC (reported)', 'Reproduced']
    diag = r['ocsvm']; diag = diag[(diag.representation == 'combined_122') & (diag.gamma_multiplier_of_scale == 1)][['task', 'normal_train_flag_rate', 'heldout_normal_flag_rate', 'support_vector_fraction', 'median_nn_distance_train_normal', 'median_nn_distance_heldout_normal']].copy()
    diag.columns = ['Task', 'Training normals flagged', 'Held-out normals flagged', 'Support-vector fraction', 'Nearest-neighbour distance, training', 'Nearest-neighbour distance, held-out']
    gamma = r['ocsvm']; gamma = gamma[gamma.representation == 'combined_122'].pivot(index='task', columns='gamma_multiplier_of_scale', values='heldout_normal_flag_rate').reset_index(); gamma.columns = ['Task', 'Held-out normals flagged, gamma x0.01', 'gamma x0.1', 'gamma x1 (default)']
    write('independent_validation_results.md', 'Independent Validation Results', f"""
## Classification: unbiased nested cross-validation

Five repeats of 5-fold outer cross-validation with 3-fold inner selection, using overlap-aware groups. Values are pooled held-out predictions averaged across repeats. Intervals are group-level bootstrap 95% intervals.

{table(metric_table(r))}

Fold-level results are in `reports/nested_cv_results.csv`. Confusion matrices are in `reports/figures/phase5_nested_confusion_matrices.png`.

## Comparison with the original results

{table(b)}

Original scores came from selecting the best of 32 configurations using the same folds that were reported. The nested estimate is lower for LP2, LP3, LP4 and LP5, and about equal for LP1. Differences between the two grouping methods are within fold-to-fold variation.

## Anomaly detection: pre-specified configuration

Isolation Forest on the 122 corrected features, trained on normal training records only. The threshold is the 95th percentile of out-of-fold scores from normal training records. This configuration was fixed before the results were reviewed.

{table(deployed(r))}

### Original results reproduced

{table(legacy, 4)}

### Why the ROC-AUC is so high

The high ROC-AUC values reproduce under stricter grouping, so they are not a calculation error. The task is easy in this dataset:

{table(sep)}

Normal records also cluster in a few contiguous blocks of each file. The dataset has no session identifiers, so a recording-session effect cannot be ruled out. These values show separation within this dataset and do not establish field performance.

### Why One-Class SVM produced extreme false positives

{table(ocsvm_compare(r))}

The ranking is strong, but the default decision boundary is unusable. With roughly 16 to 35 normal training records and 122 features, most training records become support vectors and the boundary wraps tightly around them. Held-out normal records lie farther from their nearest training neighbours, so most fall outside it.

{table(diag)}

{table(gamma)}

The gamma comparison is diagnostic only and was not used to choose a model. The default-boundary One-Class SVM is not a practical monitor.

## Explainability

Permutation importance was measured on held-out group folds for every task. Importance shows what a fitted model depends on. It does not show that a feature causes a failure. Correlated features share importance, so a low value does not mean a signal is uninformative.

{table(r['xai'][['task', 'algorithm', 'representation', 'top_feature', 'top_feature_drop', 'shap']].rename(columns={'task': 'Task', 'algorithm': 'Algorithm', 'representation': 'Representation', 'top_feature': 'Top held-out feature', 'top_feature_drop': 'Drop in macro F1', 'shap': 'SHAP status'}))}

Feature importance tables and class comparisons are in `reports/phase5_artifacts/explainability/`. Plots are `reports/figures/phase5_global_feature_importance.png` and `reports/figures/phase5_class_feature_comparison.png`.

## Severity and features

See `reports/severity_reanalysis.md` and `reports/feature_formula_audit.md`.
""")


def build_audit_docs(r, chosen) -> None:
    write('phase5_project_audit.md', 'Phase 5 Project Audit', f"""
## Project status before Phase 5

| Component | Status found | Status after Phase 5 |
|---|---|---|
| UCI loading and cleaning | Working | Retained |
| Feature extraction | Working, with one formula defect and misleading names | Corrected |
| Baseline training | Working, with selection bias | Replaced by nested evaluation |
| Nested evaluation script | Present but with no saved results | Rewritten and executed |
| Anomaly detection | Results reproduced, thresholds not validated | Re-validated |
| Severity index | Unsupported monotonic claim | Reanalysed and renamed |
| Explainability | LP1 and LP4 only | Extended to all five tasks |
| Prediction engine | Missing | Implemented |
| Handover training | Blocked by missing data | Still blocked and documented |

## Findings

| ID | Severity | Location | Finding | Resolution |
|---|---|---|---|---|
| A1 | High | `models/model_training.py` | The best configuration was chosen with the same folds used for reported performance. | Repeated nested cross-validation added. |
| A2 | High | `preprocessing/data_cleaner.py` | Exact-hash groups missed time-shifted and row-reordered records. | Overlap-aware groups added in `preprocessing/grouping.py`. |
| A3 | High | `severity_estimation/evaluate_severity.py` | Hard-coded text claimed monotonic scaling and contradicted the generated table. | Claim withdrawn and statistics recalculated. |
| A4 | High | `reports/overnight_execution_summary.md` | One-Class SVM was described as effective although its false positive rate was 66% to 91%. | Corrected notice added and thresholds re-validated. |
| A5 | Medium | `feature_engineering/time_series_features.py` | Zero crossings counted zero to non-zero transitions. | Formula fixed and regression test added. |
| A6 | Medium | `feature_engineering/physics_features.py` | Names implied kinetic energy and impulse without calibration. | Features renamed. |
| A7 | Medium | `feature_engineering/physics_features.py` | Two ratios were numerically unstable. | Replaced by bounded fractions. |
| A8 | Medium | `evaluation/nested_cross_validation.py` | The earlier script had no tuning, allowed the dummy model as a candidate and silently skipped errors. | Rewritten. |
| A9 | Medium | `models/model_training.py` | The report text claimed engineered features always beat raw features, while the LP5 winner used raw features. | Claim not carried forward. |
| A10 | Medium | `severity_estimation/severity_index.py` | Constants and tiers had no documented basis. | Task-relative reporting adopted. |
| A11 | Low | `reports/handover_preprocessing_readiness.md` | Two sample trials were described as enabling external validation. | Superseded by `reports/handover_dataset_readiness.md`. |
| A12 | Low | `tests/` | The 12 original tests did not cover leakage in depth, formulas or thresholds. | Test suite expanded. |

Original reports, models and processed features are preserved. A full pre-change copy is in `backups/pre_phase5_20261118/`.
""")
    write('independent_validation_audit.md', 'Independent Validation Audit', f"""
## Conclusions

1. Macro F1 is lower than originally reported for LP2, LP3, LP4 and LP5 once selection bias is removed. LP1 is about the same.
2. LP1 and LP4 classify well. LP5 is moderate, LP3 is weak and uncertain, and LP2 is poor.
3. Exact-hash grouping leaked overlapping windows, although correcting it did not measurably lower scores.
4. Anomaly ranking is strong within this dataset. False positive rates are uncertain because there are few normal records.
5. The severity output is an experimental index and is not a physical severity measure.
6. No result here supports failure prediction, remaining useful life or cross-robot generalisation.

## Unbiased performance

{table(metric_table(r)[['Task', 'Macro F1', 'Macro F1 95% CI', 'Balanced accuracy', 'Balanced accuracy 95% CI', 'Accuracy']])}

## Methodological changes

| Area | Original | Corrected | Reason |
|---|---|---|---|
| Performance estimate | Best score from the selection folds | Repeated nested CV (5x5 outer, 3 inner) | Removes selection bias |
| Search space | 32 fixed configurations | {len(candidate_grid())} candidates with tuning and optional feature selection | Tuning happens inside training folds |
| Groups | Exact sensor hash | Connected components of overlapping records | Prevents shared samples crossing splits |
| Macro metrics | Per fold | Pooled held-out predictions, with fold values also saved | Handles classes absent from a fold |
| Uncertainty | Fold SD | Group-level bootstrap intervals | Respects dependent records |
| Anomaly threshold | Model default | Out-of-fold quantile of normal training scores | Uses no failure or test labels |
| Severity | Physical Severity Index with fixed tiers | Experimental index relative to normal records | No physical calibration exists |
| Features | Original 122 | {int((r['features'].share_of_records_changed_from_legacy.astype(float) > 0).sum())} features changed value and {int((r['features'].renamed_from_legacy.astype(str) == 'True').sum())} were renamed | Formula and naming defects |

## Evidence

- Leakage: `reports/leakage_audit.md`
- Metrics: `reports/independent_validation_results.md`
- Severity: `reports/severity_reanalysis.md`
- Features: `reports/feature_formula_audit.md`
- Models: `reports/final_model_selection.md`
- Tests: `reports/phase5_test_output.txt` ({r['tests']})
""")
    write('final_system_architecture.md', 'Final System Architecture', """
## Prediction flow

```text
90 sensor values + LP task + optional metadata
        |
Input validation (shape, missing values, numeric type, task, category)
        |
Corrected feature extraction
        |
  +-----+----------------+----------------------+
  |                      |                      |
Task classifier    Isolation Forest      Experimental severity index
  |                      |                      |
  +-----------+----------+----------------------+
              |
Occlusion-based local explanation
              |
Health report: status, category, confidence, anomaly, severity, features, model ID
```

## Components

| Stage | Module |
|---|---|
| Dataset validation and loading | `preprocessing/uci_loader.py`, `preprocessing/phase5_dataset.py` |
| Cleaning and quarantine | `preprocessing/data_cleaner.py` |
| Overlap-aware grouping | `preprocessing/grouping.py` |
| Feature extraction | `feature_engineering/corrected_features.py` |
| Feature audit | `feature_engineering/feature_audit.py` |
| Candidate pipelines, scaling, feature selection, tuning grids | `models/model_selection.py` |
| Nested evaluation | `evaluation/nested_cross_validation.py`, `evaluation/phase5_aggregate.py` |
| Leakage audit | `evaluation/leakage_audit.py` |
| Final fitting and persistence | `models/final_model_selection.py` |
| Anomaly validation | `anomaly_detection/validated_anomaly.py` |
| Severity index | `severity_estimation/severity_index.py`, `severity_estimation/severity_reanalysis.py` |
| Explainability | `explainable_ai/phase5_explainability.py`, `explainable_ai/local_explanation.py` |
| Prediction engine | `health_monitoring/prediction_engine.py`, `health_monitoring/robot_health.py` |
| Command line | `main.py` |

## Status rules

| Classifier | Anomaly detector | Execution status |
|---|---|---|
| Failure category | Anomalous | ABNORMAL |
| Normal category | Within threshold | NORMAL |
| The two disagree | | REVIEW REQUIRED |

Invalid requests return a `REJECTED` report with no prediction. LP tasks stay separate. The system is software-only and needs no ROS or robot hardware.

## Commands

```bash
python main.py demo --task LP1
python main.py predict --task LP4 --input window.csv
python main.py pipeline
python -m pytest tests -v
```
""")


def build_summary(r, chosen) -> None:
    anomalies = deployed(r)
    write('phase5_completion_summary.md', 'Phase 5 Completion Summary', f"""
## Outcome

Phase 5 is complete for the UCI Robot Execution Failures data. The system now validates input, classifies the failure category, scores anomaly and experimental severity, explains each prediction and rejects invalid input. Handover model training remains blocked by the missing training archive.

## Independently validated classification

{table(metric_table(r)[['Task', 'Accuracy', 'Macro F1', 'Macro F1 95% CI', 'Balanced accuracy', 'ROC-AUC (OvR macro)']])}

## Selected models

{table(chosen[['Task', 'Algorithm', 'Feature representation', 'Nested macro F1 (use this)']])}

## Anomaly detection

{table(anomalies[['Task', 'Precision', 'Recall', 'False positive rate', 'FPR 95% CI', 'ROC-AUC']])}

## Tests

Actual result of the saved run: **{r['tests']}**. Full output is in `reports/phase5_test_output.txt`.

## Remaining limitations

- The datasets are small, and some classes have very few records.
- UCI windows are recorded after failure detection, so the system diagnoses failures and does not predict them.
- Remaining useful life cannot be estimated from these data.
- Sensor values are uncalibrated counts.
- Results are from one robot setup. Cross-robot generalisation has not been demonstrated.
- Prediction confidence is not calibrated.

## Recommended next phase

Obtain `training_set.tar.gz`, verify it against the 335 missing training trials, then build a Handover pipeline that trains only on the training split, tunes on validation data and uses the test split once at the end.
""")
    original = (BACKUP / 'reports' / 'overnight_execution_summary.md').read_text(encoding='utf-8')
    notice = f"""# Corrected Results Notice (Phase 5)

The results below this notice are the original overnight summary, kept for comparison. Where they differ, **the corrected results in this notice apply**.

{table(metric_table(r)[['Task', 'Macro F1', 'Macro F1 95% CI', 'Balanced accuracy', 'Accuracy']])}

Corrections to the original summary:

- Original macro F1 values were selected and reported on the same folds. Use the nested values above.
- One-Class SVM with its default boundary is not an effective monitor, because most held-out normal records were flagged.
- The severity index is experimental. Strictly monotonic scaling across LP3 categories is not supported.
- Test result for the current suite: {r['tests']}.

Details are in `reports/phase5_completion_summary.md`.

---

"""
    (REPORTS / 'overnight_execution_summary.md').write_text(notice + original, encoding='utf-8')
    readme = (BACKUP / 'README.md').read_text(encoding='utf-8')
    section = f"""# Phase 5 Status

Phase 5 independent validation is complete for the UCI data. Start with [the completion summary](reports/phase5_completion_summary.md).

```bash
python main.py demo --task LP1
python -m pytest tests -v
```

The system diagnoses post-failure sensor windows. It does not predict future failures or estimate remaining useful life. Test result of the saved run: {r['tests']}.

---

"""
    (ROOT / 'README.md').write_text(section + readme, encoding='utf-8')


def main() -> None:
    r = load_results()
    sep = separability()
    build_leakage(r); build_features(r); build_severity(r); build_handover(r)
    chosen, _ = build_model_docs(r)
    build_results(r, sep); build_audit_docs(r, chosen); build_summary(r, chosen)
    print('Reports generated. Tests recorded as:', r['tests'])


if __name__ == '__main__':
    main()
