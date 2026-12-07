"""Phase 11 page - Research extensions: new experiments added after the Phase 10 submission check.

Every number is read from reports/phase11_artifacts/. Frozen models and the Phase 5-10 results are unchanged.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.config import COLORS, ROOT
from dashboard.components import charts, metric_cards as mc, status_indicators as si, tables

A = ROOT / 'reports' / 'phase11_artifacts'
METHOD_NAMES = {'target_only': 'Target robot only', 'pooled': 'Source + target, shared scaling', 'pooled_target_norm': 'Source + target, per-robot scaling', 'coral': 'Source (CORAL-aligned) + target'}
PALETTE = ['#4C9BE8', '#F5A524', '#3DBE8B', '#C084FC']


def _read(name: str) -> pd.DataFrame | None:
    path = A / name
    return pd.read_csv(path) if path.exists() else None


def adaptation() -> None:
    st.subheader('A. How many labelled trials from a new robot are needed? (Handover)')
    s, meta = _read('expA_handover_adaptation_summary.csv'), A / 'expA_meta.json'
    if s is None:
        si.not_available(st, 'Experiment A', 'Run python -m phase11.handover_adaptation.')
        return
    import json
    ref = json.loads(meta.read_text()) if meta.exists() else {}
    for direction, part in s.groupby('direction'):
        target = direction.split('_to_')[1]
        fig = go.Figure()
        for (method, m), color in zip(part.groupby('method', sort=False), PALETTE):
            m = m.sort_values('k_target')
            fig.add_trace(go.Scatter(x=m.k_target, y=m.test_macro_f1_mean, mode='lines+markers', name=METHOD_NAMES.get(method, method), line=dict(color=color),
                                     error_y=dict(type='data', symmetric=False, array=m.ci95_high - m.test_macro_f1_mean, arrayminus=m.test_macro_f1_mean - m.ci95_low, thickness=1)))
        within = ref.get(f'reference_within_{target}')
        if within is not None:
            fig.add_hline(y=within, line=dict(color=COLORS['NORMAL'], dash='dash'), annotation_text=f'Phase 7 within-{target} model ({within:.3f})')
        fig.update_layout(title=f'{direction.replace("_", " ")}: test macro F1 vs labelled {target} training trials (95% CI)', height=380,
                          xaxis_title=f'Labelled {target} training trials used', yaxis=dict(title='Test macro F1', range=[0, 0.8]))
        charts.show(st, fig, key=f'xa_{direction}')
    tables.show(st, s)
    st.caption('Classifier settings are fixed to the frozen Phase 7 source models. Each k > 0 point averages 10 random stratified samples of target trials. '
               'The test partition was used only for scoring; the Phase 7 locked results are unchanged.')


def rocket() -> None:
    st.subheader('B. Raw time-series models vs hand-made features (UCI LP1-LP5)')
    s = _read('expB_uci_rocket_summary.csv')
    if s is None:
        si.not_available(st, 'Experiment B', 'Run python -m phase11.uci_minirocket.')
        return
    tables.show(st, s)
    st.caption('Same 5 x 5 group-aware outer folds as Phase 5. Difference = rocket model minus Phase 5 nested model; the interval is a paired bootstrap over independent record groups.')


def calibration() -> None:
    st.subheader('C. Calibrated confidence and 90% prediction sets')
    s, bins = _read('expC_calibration_conformal.csv'), _read('expC_reliability_bins.csv')
    if s is None:
        si.not_available(st, 'Experiment C', 'Run python -m phase11.calibration.')
        return
    tables.show(st, s[['model', 'temperature', 'ece_raw', 'ece_calibrated', 'brier_raw', 'brier_calibrated', 'test_coverage', 'min_class_coverage', 'mean_set_size', 'singleton_rate']])
    if bins is not None:
        choice = st.selectbox('Reliability diagram for', sorted(bins.model.unique()), key='xc_model')
        fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(dash='dot', color=COLORS['muted']), name='perfect calibration'))
        for kind, color in (('raw', COLORS['ABNORMAL']), ('calibrated', COLORS['NORMAL'])):
            b = bins[(bins.model == choice) & (bins.kind == kind)]
            fig.add_trace(go.Scatter(x=b.mean_confidence, y=b.accuracy, mode='lines+markers', name=kind, line=dict(color=color), text=b['count'], hovertemplate='conf %{x:.2f}, acc %{y:.2f}, n=%{text}'))
        fig.update_layout(title='Reliability on test data: accuracy vs confidence', xaxis=dict(title='Mean confidence in bin', range=[0, 1]), yaxis=dict(title='Accuracy in bin', range=[0, 1]), height=380)
        charts.show(st, fig, key='xc_rel')
    st.caption('Temperature scaling changes only how confident the model claims to be; the predicted class never changes. Coverage below 90% means the validation data did not represent the test data (distribution shift).')


def percentile() -> None:
    st.subheader('D. Anomaly-score percentile (proposed replacement for the experimental severity index)')
    s = _read('expD_anomaly_percentile.csv')
    if s is None:
        si.not_available(st, 'Experiment D', 'Run python -m phase11.anomaly_reference.')
        return
    tables.show(st, s)
    st.caption('The percentile ranks a score against held-out normal recordings. It works for every detector, needs no hand-chosen weights, and makes no damage claim.')


def replay() -> None:
    st.subheader('E. Event-level replay of recorded UR3 cycles')
    s = _read('expE_ur3_replay_event_metrics.csv')
    if s is None:
        si.not_available(st, 'Experiment E', 'Run python -m phase11.ur3_replay.')
        return
    tables.show(st, s)
    st.caption('Replay of recorded data (about one row per second), not live monitoring. See the Recorded Replay page to step through a validation cycle.')


def commissioning() -> None:
    st.subheader('F-G. A small commissioning sample from the new condition')
    v, g = _read('expF_voraus_fewshot_summary.csv'), _read('expG_me_ad_fewshot.csv')
    if v is None or g is None:
        si.not_available(st, 'Experiments F and G', 'Run python -m phase11.few_shot_shift.')
        return
    left, right = st.columns(2)
    fig = go.Figure(go.Scatter(x=v.k_per_class * 10, y=v.macro_f1_mean, mode='lines+markers', line=dict(color=PALETTE[0]),
                               error_y=dict(type='data', symmetric=False, array=v.macro_f1_max - v.macro_f1_mean, arrayminus=v.macro_f1_mean - v.macro_f1_min)))
    fig.update_layout(title='voraus-AD: labelled samples from the new settings', xaxis_title='Labelled samples added (10 classes x k)', yaxis=dict(title='Macro F1', range=[0, 1]), height=360)
    with left:
        charts.show(st, fig, key='xfg_v')
    fig = go.Figure()
    for (task, d), color in zip(g[g.operations == 'unseen'].groupby('task'), PALETTE):
        r = pd.concat([d[(d.method == 'frozen') & (d.k_new_normal_cycles == 0)], d[d.method == 'renormalise']]).sort_values('k_new_normal_cycles')
        fig.add_trace(go.Scatter(x=r.k_new_normal_cycles, y=r.roc_auc, mode='lines+markers', name=task.replace('official_', ''), line=dict(color=color)))
    fig.update_layout(title='ME-AD: healthy cycles of the new operation (no fault labels)', xaxis_title='Healthy new-operation cycles used', yaxis=dict(title='ROC-AUC', range=[0, 1.05]), height=360)
    with right:
        charts.show(st, fig, key='xfg_m')
    tables.show(st, g)
    st.caption('voraus-AD: 10 seeds, error bars show the range. ME-AD: the frozen detector re-standardised with the first k healthy cycles; '
               'faulty ME-AD cycles are the last of a degradation sequence, so part of the separation may reflect drift.')


def render() -> None:
    mc.header(st, 'Research Extensions (Phase 11)', 'New experiments that address the main limitations found in Phases 5-10.')
    si.banner(st, 'Status', 'NEW EXPERIMENTS', 'These results are additional. The frozen models and every Phase 5-10 result are unchanged.', tone='WARNING')
    adaptation(); rocket(); calibration(); percentile(); replay(); commissioning()
