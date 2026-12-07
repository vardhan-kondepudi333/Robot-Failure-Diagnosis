"""Page 9 - Cross-robot and cross-dataset analysis (only experiments that were actually run)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.config import COLORS
from dashboard.components import charts, metric_cards as mc, status_indicators as si, tables
from dashboard.services import registry_service as reg, results_service as rs


def render() -> None:
    mc.header(st, 'Cross-Robot and Cross-Dataset Analysis', 'Generalisation results exactly as measured in Phase 7 and Phase 8A.')
    si.banner(st, 'Cross-robot generalisation', 'NOT DEMONSTRATED', 'Every cross-robot test scored significantly below a model trained on the target robot (Phase 7).', tone='ABNORMAL')

    st.subheader('1. Robot platform comparison')
    rows = [{'dataset': d.name, 'robot platform': d.robot_platform, 'sensors': ', '.join(d.sensor_modalities), 'format': d.sensor_format,
             'robots with shared labels': 2 if d.dataset_id == reg.HANDOVER else 1} for d in reg.datasets()]
    tables.show(st, pd.DataFrame(rows))
    st.caption('Only the Handover dataset contains two robots with the same failure labels, so it is the only valid cross-robot experiment.')

    st.subheader('2-3. Cross-robot performance (Handover, Phase 7 test set)')
    metrics = rs.p7_metrics()
    keep = metrics[metrics.evaluation.str.startswith(('within_', 'cross_'))].copy()
    fig = go.Figure(go.Bar(x=keep.evaluation, y=keep.macro_f1, marker_color=[COLORS['NORMAL'] if e.startswith('within') else COLORS['ABNORMAL'] for e in keep.evaluation],
                           error_y=dict(type='data', symmetric=False, array=keep.macro_f1_ci95_high - keep.macro_f1, arrayminus=keep.macro_f1 - keep.macro_f1_ci95_low, color=COLORS['text'])))
    fig.update_layout(title='Macro F1 within each robot vs transferred from the other robot (95% CI)', yaxis=dict(range=[0, 1], title='Test macro F1'), height=400)
    charts.show(st, fig, key='cr_bar')
    diff = rs.p7_cross_robot()
    charts.show(st, charts.interval_bars(diff, 'experiment', 'macro_f1_difference', 'ci95_low', 'ci95_high', 'Macro F1 difference: cross-robot minus within-target-robot', 'Difference in macro F1'), key='cr_diff')
    tables.show(st, diff)
    st.markdown('**Why performance degrades (Phase 7 report):** Toyota HSR wrench values come from a wrist force/torque sensor, while Kinova Gen3 values are '
                'simulated from joint torques, so robot and sensing differences cannot be separated. Re-scaling target signals with the target robot\'s own unlabelled '
                'statistics only partly helps (Kinova to HSR: -0.241 to -0.147; HSR to Kinova: no improvement). Kinova has only 54 test trials.')

    st.subheader('4. Cross-dataset performance')
    exp = rs.p8_cross_dataset()
    tables.show(st, exp)
    st.caption('No failure-transfer experiment exists among the datasets: no two datasets share a robot, and no failure category has a matching definition across robots.')

    st.subheader('5. Recording-setting generalisation (voraus-AD)')
    results = rs.p8_classification()
    vor = results[results.dataset_id == 'additional_dataset_02'][['task', 'test_macro_f1', 'test_macro_f1_ci95_low', 'test_macro_f1_ci95_high', 'test_accuracy', 'validation_method']]
    charts.show(st, charts.metric_bars(vor, 'task', ['test_macro_f1', 'test_accuracy'], 'voraus-AD: known recording settings vs unseen settings', ci=('test_macro_f1', 'test_macro_f1_ci95_low', 'test_macro_f1_ci95_high')), key='cr_vor')
    st.markdown('Macro F1 falls from 0.975 when recording settings repeat between training and test to **0.300** when whole settings are held out. '
                'Diagnosis depends strongly on session effects, so only the unseen-settings result is quoted.')
    anomaly = rs.p8_anomaly()
    me = anomaly[(anomaly.dataset_id == 'additional_dataset_05') & anomaly.saved_primary_model.astype(bool)][['task', 'roc_auc', 'recall', 'false_positive_rate']]
    me = me.assign(operations=me.task.map({'official_task_1': 'seen', 'official_task_3': 'seen', 'official_task_7': 'seen', 'official_task_2': 'unseen', 'official_task_4': 'unseen',
                                           'official_task_5': 'unseen', 'official_task_6': 'unseen'}))
    fig = go.Figure(go.Bar(x=me.task, y=me.roc_auc, marker_color=[COLORS['NORMAL'] if o == 'seen' else COLORS['ABNORMAL'] for o in me.operations], text=me.operations, textposition='outside'))
    fig.add_hline(y=0.5, line_dash='dash', line_color=COLORS['muted'], annotation_text='chance')
    fig.update_layout(title='ME-AD Isolation Forest test ROC-AUC: training operations seen vs unseen', yaxis=dict(range=[0, 1.1], title='ROC-AUC'), height=380)
    charts.show(st, fig, key='cr_me')

    st.subheader('6. Domain shift observations')
    shift = rs.p8_channel_shift()
    sep = rs.p8_domain_separability()
    c1, c2 = st.columns([1.4, 1])
    with c1:
        charts.show(st, charts.importance_bar(shift, 'channel', 'wasserstein_in_pooled_std', 'UR3 vs UR3e joint current: Wasserstein distance (pooled SD units)', top=10, x_title='Distance'), key='cr_shift')
    with c2:
        if sep:
            mc.cards(st, [('Domain ROC-AUC', f"{sep['domain_auc_mean']:.3f}", f"UR3 vs UR3e normal data, {int(sep['folds'])}-fold")])
        st.caption('A classifier separates normal UR3 and UR3e joint-current samples almost perfectly, so matching signal names do not imply matching physical meaning.')
    tables.show(st, shift)
