"""Page 8 - Model performance and research results (read from saved evaluations)."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from dashboard import config as C
from dashboard.components import charts, metric_cards as mc, status_indicators as si, tables
from dashboard.services import registry_service as reg, results_service as rs

NOT_COMPARABLE = ('Scores from different datasets must not be compared or ranked. Each dataset has its own robot, labels, class balance and validation design.')
TRAINING_NOTE = 'Training-set scores were not saved by Phases 5, 7 or 8A and are not computed here, because they say nothing about generalisation.'


def _uci() -> None:
    summary = rs.p5_nested_summary()
    st.markdown('**Result type: repeated nested group-aware cross-validation** (5 repeats x 5 outer folds). UCI has no separate held-out test partition.')
    view = summary[['task', 'records', 'independent_groups', 'classes', 'pooled_accuracy', 'pooled_f1_macro', 'f1_macro_ci95_low', 'f1_macro_ci95_high', 'pooled_f1_weighted',
                    'pooled_balanced_accuracy', 'pooled_precision_macro', 'pooled_recall_macro', 'fold_mean_roc_auc_ovr_macro', 'baseline_most_frequent_pooled_f1_macro', 'mean_inner_selection_f1_macro']]
    view = view.rename(columns={'pooled_accuracy': 'accuracy', 'pooled_f1_macro': 'macro F1', 'f1_macro_ci95_low': 'macro F1 CI low', 'f1_macro_ci95_high': 'macro F1 CI high',
                                'pooled_f1_weighted': 'weighted F1', 'pooled_balanced_accuracy': 'balanced accuracy', 'pooled_precision_macro': 'precision (macro)',
                                'pooled_recall_macro': 'recall (macro)', 'fold_mean_roc_auc_ovr_macro': 'ROC-AUC (OvR, fold mean)', 'baseline_most_frequent_pooled_f1_macro': 'majority baseline macro F1',
                                'mean_inner_selection_f1_macro': 'inner selection macro F1 (optimistic)'})
    tables.show(st, view)
    charts.show(st, charts.metric_bars(view, 'task', ['macro F1', 'balanced accuracy', 'accuracy'], 'UCI nested cross-validation (outer folds)', ci=('macro F1', 'macro F1 CI low', 'macro F1 CI high')), key='mp_uci_bar')
    models = rs.p5_selected_models()[['task', 'model_id', 'algorithm', 'representation', 'training_records', 'training_groups', 'confidence_type']]
    st.markdown('**Served models** (fitted on all records after nested evaluation)')
    tables.show(st, models)
    task = st.selectbox('Confusion matrix (pooled over nested repeats)', ['LP1', 'LP2', 'LP3', 'LP4', 'LP5'], key='mp_uci_cm')
    matrix = rs.p5_confusion(task)
    if matrix is not None:
        charts.show(st, charts.confusion(matrix, f'{task} nested-CV confusion matrix (counts summed over 5 repeats)'), key='mp_uci_cmf')
    st.markdown('**Anomaly detection (Phase 5, pre-specified Isolation Forest, out-of-fold)**')
    an = rs.p5_anomaly()[['task', 'normal_records', 'failure_records', 'precision', 'recall', 'f1', 'false_positive_rate', 'false_negative_rate', 'fpr_ci95_low', 'fpr_ci95_high', 'roc_auc_mean_of_folds']]
    tables.show(st, an)


def _handover() -> None:
    metrics = rs.p7_metrics()
    main = metrics[metrics.evaluation == 'main_all_robots'].iloc[0]
    st.markdown('**Result type: one-time held-out test evaluation of the frozen Phase 7 model.** Training 327 trials, validation 100 trials, test 148 usable trials.')
    mc.cards(st, [('Test macro F1', f'{main.macro_f1:.3f}', f'95% CI {main.macro_f1_ci95_low:.3f} to {main.macro_f1_ci95_high:.3f}'), ('Test accuracy', f'{main.accuracy:.3f}', f'95% CI {main.accuracy_ci95_low:.3f} to {main.accuracy_ci95_high:.3f}'),
                  ('Usable test trials', int(main.n), '3 flat recordings excluded'), ('Balanced accuracy', f'{main.balanced_accuracy:.3f}', 'test')])
    st.write('')
    show = metrics[metrics.evaluation.isin(['main_all_robots', 'baseline_majority', 'baseline_metadata', 'baseline_duration'])]
    tables.show(st, show)
    c1, c2 = st.columns(2)
    with c1:
        charts.show(st, charts.confusion(rs.p7_confusion(), 'Handover test confusion matrix (148 trials)'), key='mp_h_cm')
    with c2:
        per = rs.p7_per_class()
        charts.show(st, charts.metric_bars(per, 'outcome', ['precision', 'recall', 'f1'], 'Per-class test scores'), key='mp_h_pc')
    st.markdown('**Test subgroups**')
    tables.show(st, rs.p7_subgroups())
    st.caption('Validation results were used only to select the model; see reports/phase7_artifacts/validation_leaderboard.csv. These values are read from frozen files and are not recomputed.')


def _phase8(dataset_id: str) -> None:
    results = rs.p8_classification()
    rows = results[results.dataset_id == dataset_id]
    served = {t.task for t in reg.dataset(dataset_id).tasks}
    if not rows.empty:
        st.markdown('**Classification - result type: one-time test evaluation after selection on validation data**')
        view = rows.assign(served=rows.task.map(lambda t: 'served' if t in served else 'OPTIMISTIC CHECK ONLY - not served'))
        cols = ['task', 'served', 'selected_algorithm', 'train_rows', 'val_rows', 'test_rows', 'test_groups', 'val_macro_f1', 'test_accuracy', 'test_macro_f1', 'test_macro_f1_ci95_low',
                'test_macro_f1_ci95_high', 'test_weighted_f1', 'test_balanced_accuracy', 'test_macro_precision', 'test_macro_recall', 'test_roc_auc', 'baseline_majority_macro_f1']
        tables.show(st, view[cols].rename(columns=lambda c: c.replace('test_', 'test ').replace('val_', 'validation ').replace('_', ' ')))
        if dataset_id == 'additional_dataset_02':
            st.warning('voraus-AD: quote only the unseen-recording-settings result (test macro F1 0.300). The known-settings result shares recording settings between training and test, so it is optimistic.')
        charts.show(st, charts.metric_bars(view[view.served == 'served'], 'task', ['test_macro_f1', 'test_balanced_accuracy', 'test_accuracy'], 'Served classifiers: test scores',
                                           ci=('test_macro_f1', 'test_macro_f1_ci95_low', 'test_macro_f1_ci95_high')), key=f'mp_{dataset_id}_bar')
        for task in rows.task:
            matrix = rs.p8_confusion(dataset_id, task)
            if matrix is not None:
                matrix.columns = [reg.display_class(dataset_id, task, str(c).replace('predicted: ', '')) for c in matrix.columns]
                matrix.index = [reg.display_class(dataset_id, task, str(i).replace('true: ', '')) for i in matrix.index]
                charts.show(st, charts.confusion(matrix, f'{task}: test confusion matrix'), key=f'mp_{dataset_id}_{task}_cm')
        st.caption('Validation macro F1 is the selection score. ' + TRAINING_NOTE)
    anomaly = rs.p8_anomaly()
    anomaly = anomaly[anomaly.dataset_id == dataset_id]
    if not anomaly.empty:
        st.markdown('**Anomaly detection - all detectors on the test partition.** Isolation Forest was fixed in advance as the saved model, so no test result selected a detector.')
        view = anomaly.assign(saved=anomaly.saved_primary_model.map({True: 'saved (Isolation Forest)', False: 'comparison only'}),
                              served=anomaly.task.map(lambda t: 'served' if t in served else 'NOT SERVED'))
        cols = [c for c in ['task', 'detector', 'saved', 'served', 'train_normal_rows', 'val_normal_rows', 'test_rows', 'test_anomalies', 'precision', 'recall', 'f1', 'false_positive_rate',
                            'false_negative_rate', 'roc_auc', 'pr_auc', 'mean_auroc_across_anomaly_types'] if c in view]
        tables.show(st, view[cols])
        if dataset_id == 'additional_dataset_05':
            st.warning('ME-AD tasks 2, 4, 5 and 6 test on operations unseen in training. Their detectors failed (several ROC-AUC values below 0.5), so they are not served. '
                       'Task 1 scores perfectly even on joints unrelated to the fault, so it is not proof of joint 3 fault detection.')


def render() -> None:
    mc.header(st, 'Model Performance and Research Results', 'Saved evaluation results for every dataset, shown separately.')
    mc.scope(st, NOT_COMPARABLE)
    st.markdown(f"{si.badge('TEST')} held-out test (Phase 7, 8A) &nbsp; {si.badge('NESTED CV')} UCI outer folds &nbsp; {si.badge('VALIDATION')} model selection only &nbsp; "
                f"{si.badge('TRAINING')} not reported", unsafe_allow_html=True)
    st.write('')
    datasets = reg.datasets()
    tabs = st.tabs([d.name for d in datasets])
    for tab, d in zip(tabs, datasets):
        with tab:
            st.caption(f'{d.robot_platform} · {d.sensor_format}')
            try:
                if d.dataset_id == reg.UCI:
                    _uci()
                elif d.dataset_id == reg.HANDOVER:
                    _handover()
                else:
                    _phase8(d.dataset_id)
            except FileNotFoundError as exc:
                st.error(str(exc))
            for t in d.tasks:
                if t.metrics:
                    pass
            st.caption('Validation methods: ' + ' | '.join(sorted({t.validation_method for t in d.tasks})))
    st.info('Cross-robot and cross-dataset results are on the Cross-Robot Analysis page.')
    _ = json, pd, C
