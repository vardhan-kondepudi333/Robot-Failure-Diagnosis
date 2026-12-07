"""Phase 9: build the consolidated results table from saved result files only."""
import json, pandas as pd, numpy as np
from pathlib import Path
R = Path('reports'); P5, P7, P8 = R/'phase5_artifacts', R/'phase7_artifacts', R/'phase8a_artifacts'
reg = json.load(open('data/metadata/dataset_registry.json'))['datasets']
NAME = {'uci_robot_execution_failures':'UCI Robot Execution Failures','handover_failure_detection':'Handover Failure Detection','additional_dataset_01':'UR3 CobotOps',
        'additional_dataset_02':'voraus-AD','additional_dataset_03':'KUKA LWR4+ Joint Torque Collisions','additional_dataset_04':'AURSAD','additional_dataset_05':'ME-AD'}
PLAT = {k: v['robot_platform'] for k, v in reg.items()}
rows = []
def add(**k): rows.append(k)
# UCI nested CV
ns = pd.read_csv(P5/'nested_cv_summary.csv'); sel = pd.read_csv(P5/'final_selected_models.csv').set_index('task')
for r in ns.itertuples():
    add(dataset=NAME['uci_robot_execution_failures'], robot_platform=PLAT['uci_robot_execution_failures'], task=r.task, task_type='classification', model=sel.loc[r.task,'algorithm'],
        feature_representation=sel.loc[r.task,'representation'], train_n=f'{r.records} records ({r.independent_groups} groups), 5x5 outer folds', val_n='inner 3-fold', test_n='outer folds',
        result_type='nested cross-validation', validation_strategy='Repeated nested group-aware CV (overlap groups)', accuracy=r.pooled_accuracy, macro_f1=r.pooled_f1_macro,
        weighted_f1=r.pooled_f1_weighted, balanced_accuracy=r.pooled_balanced_accuracy, precision=r.pooled_precision_macro, recall=r.pooled_recall_macro, roc_auc=r.fold_mean_roc_auc_ovr_macro,
        ci95_low=r.f1_macro_ci95_low, ci95_high=r.f1_macro_ci95_high, served='yes', source='reports/phase5_artifacts/nested_cv_summary.csv', notes='')
an5 = pd.read_csv(R/'validated_anomaly_results.csv'); an5 = an5[an5.prespecified_deployment_config.astype(bool)]
for r in an5.itertuples():
    add(dataset=NAME['uci_robot_execution_failures'], robot_platform=PLAT['uci_robot_execution_failures'], task=f'{r.task} anomaly', task_type='anomaly_detection', model='Isolation_Forest',
        feature_representation=r.representation, train_n=f'{r.normal_records} normal', val_n='out-of-fold normal (threshold)', test_n=f'{r.normal_records} normal / {r.failure_records} failure (OOF)',
        result_type='nested cross-validation (out-of-fold)', validation_strategy='Grouped CV, 5 repeats; threshold q95 of OOF normal scores', precision=r.precision, recall=r.recall, f1=r.f1,
        false_positive_rate=r.false_positive_rate, false_negative_rate=r.false_negative_rate, roc_auc=r.roc_auc_mean_of_folds, served='yes', source='reports/validated_anomaly_results.csv', notes='LP3 not evaluated (same records as LP2)')
# Handover
m7 = pd.read_csv(P7/'test_metrics.csv')
for r in m7.itertuples():
    kind = 'held-out test' if r.evaluation in ('main_all_robots',) else ('cross-robot test' if r.evaluation.startswith('cross') else ('within-robot test' if r.evaluation.startswith('within') else 'baseline (test)'))
    add(dataset=NAME['handover_failure_detection'], robot_platform=PLAT['handover_failure_detection'], task=f'outcome_classification [{r.evaluation}]', task_type='classification',
        model='Hist_Gradient_Boosting (per_robot scaling)' if r.evaluation=='main_all_robots' else r.evaluation, feature_representation='130 wrench features',
        train_n=327 if r.evaluation=='main_all_robots' else '', val_n=100 if r.evaluation=='main_all_robots' else '', test_n=int(r.n), result_type=kind,
        validation_strategy='Official train/val/test partitions; one frozen test evaluation', accuracy=r.accuracy, macro_f1=r.macro_f1, balanced_accuracy=r.balanced_accuracy,
        ci95_low=r.macro_f1_ci95_low, ci95_high=r.macro_f1_ci95_high, served='yes' if r.evaluation=='main_all_robots' else 'no', source='reports/phase7_artifacts/test_metrics.csv', notes='')
for r in pd.read_csv(P7/'test_subgroups.csv').itertuples():
    add(dataset=NAME['handover_failure_detection'], robot_platform=r.evaluation.split(': ')[1] if 'robot' in r.evaluation else PLAT['handover_failure_detection'], task=f'outcome_classification [{r.evaluation}]',
        task_type='classification', model='Hist_Gradient_Boosting (per_robot scaling)', feature_representation='130 wrench features', test_n=int(r.n), result_type='held-out test (subgroup)',
        validation_strategy='Subgroup of the frozen test evaluation', accuracy=r.accuracy, macro_f1=r.macro_f1, balanced_accuracy=r.balanced_accuracy, ci95_low=r.macro_f1_ci95_low, ci95_high=r.macro_f1_ci95_high,
        served='yes', source='reports/phase7_artifacts/test_subgroups.csv', notes='')
# Phase 8A classification
served = {(k, t) for k, v in reg.items() for t in (v.get('supported_tasks') or {})}
for r in pd.read_csv(P8/'model_results.csv').itertuples():
    ds = r.dataset_id; fs = f'{r.feature_count} engineered features'
    common = dict(dataset=NAME[ds], robot_platform=PLAT[ds], task=r.task, task_type='classification', model=r.selected_algorithm, feature_representation=fs, train_n=r.train_rows, val_n=r.val_rows,
                  test_n=r.test_rows, validation_strategy=r.validation_method, source='reports/phase8a_artifacts/model_results.csv')
    opt = r.task.endswith('known_settings')
    add(**common, result_type='validation (selection score)', macro_f1=r.val_macro_f1, served='yes' if (ds, r.task) in served else 'no', notes='optimistic: used to select the model')
    add(**common, result_type='held-out test (repeated recording settings - optimistic)' if opt else ('held-out test (unseen recording settings)' if 'unseen' in r.task else 'held-out test'),
        accuracy=r.test_accuracy, macro_f1=r.test_macro_f1, weighted_f1=r.test_weighted_f1, balanced_accuracy=r.test_balanced_accuracy, precision=r.test_macro_precision, recall=r.test_macro_recall,
        roc_auc=r.test_roc_auc, ci95_low=r.test_macro_f1_ci95_low, ci95_high=r.test_macro_f1_ci95_high, served='yes' if (ds, r.task) in served else 'no',
        notes=('OPTIMISTIC CHECK ONLY; not served' if opt else '') + f' majority-baseline macro F1 {r.baseline_majority_macro_f1:.3f}')
an = pd.read_csv(P8/'anomaly_results.csv').merge(pd.read_csv(P8/'anomaly_extra_metrics.csv'), on=['dataset_id','task','detector'], how='left')
for r in an.itertuples():
    ds = r.dataset_id
    rt = 'held-out test'
    if ds == 'additional_dataset_05' and r.task in ('official_task_2','official_task_4','official_task_5','official_task_6'): rt = 'held-out test (unseen operations)'
    add(dataset=NAME[ds], robot_platform=PLAT[ds], task=r.task, task_type='anomaly_detection', model=r.detector + (' (saved)' if r.saved_primary_model else ' (comparison)'),
        feature_representation='same engineered features as classifiers', train_n=f'{r.train_normal_rows} normal', val_n=f'{r.val_normal_rows} normal (threshold)', test_n=f'{r.test_rows} ({r.test_anomalies} anomalous)',
        result_type=rt, validation_strategy=r.validation_method, precision=r.precision, recall=r.recall, f1=r.f1, false_positive_rate=r.false_positive_rate, false_negative_rate=r.false_negative_rate,
        roc_auc=r.roc_auc, pr_auc=getattr(r, 'pr_auc', np.nan), served='yes' if (ds, r.task) in served and r.saved_primary_model else 'no', source='reports/phase8a_artifacts/anomaly_results.csv', notes='')
# Cross-robot differences & cross-dataset
for r in pd.read_csv(P7/'cross_robot_differences.csv').itertuples():
    add(dataset=NAME['handover_failure_detection'], robot_platform='Toyota HSR / Kinova Gen3', task=f'{r.experiment} minus {r.compared_with}', task_type='classification', model='per-source-robot models',
        result_type='cross-robot difference', macro_f1=r.macro_f1_difference, ci95_low=r.ci95_low, ci95_high=r.ci95_high, served='no', source='reports/phase7_artifacts/cross_robot_differences.csv',
        notes='difference in test macro F1 (negative = worse than within-robot)')
sep = json.load(open(P8/'cross_dataset_domain_separability.json'))
add(dataset='UR3 CobotOps vs AURSAD', robot_platform='UR3 vs UR3e', task='domain separability (normal joint current)', task_type='domain classification', model='domain classifier',
    result_type='cross-dataset', roc_auc=sep['domain_auc_mean'], served='no', source='reports/phase8a_artifacts/cross_dataset_domain_separability.json', notes=f"{int(sep['folds'])}-fold; SD {sep['domain_auc_sd']:.4f}")
for r in pd.read_csv(P8/'cross_dataset_experiments.csv').itertuples():
    add(dataset='All Phase 8A datasets', robot_platform='multiple', task=r.experiment, task_type='cross-dataset', result_type=f'cross-dataset ({r.status})', served='no',
        source='reports/phase8a_artifacts/cross_dataset_experiments.csv', notes=r.reason)
cols = ['dataset','robot_platform','task','task_type','model','feature_representation','train_n','val_n','test_n','result_type','validation_strategy','accuracy','macro_f1','weighted_f1','balanced_accuracy',
        'precision','recall','f1','false_positive_rate','false_negative_rate','roc_auc','pr_auc','ci95_low','ci95_high','served','source','notes']
out = pd.DataFrame(rows).reindex(columns=cols)
out.to_csv('reports/phase9_consolidated_results.csv', index=False, float_format='%.4f')
print(out.shape); print(out.result_type.value_counts())
# sanity: preserved results
m = out[(out.dataset=='Handover Failure Detection') & (out.result_type=='held-out test')].iloc[0]; print('handover', round(m.macro_f1,3), m.accuracy, m.test_n)
v = out[(out.task=='failure_diagnosis_unseen_settings') & out.result_type.str.startswith('held-out')].iloc[0]; print('voraus', round(v.macro_f1,3))
