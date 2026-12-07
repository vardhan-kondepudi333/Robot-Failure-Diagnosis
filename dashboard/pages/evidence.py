"""Phase 13 page - Evidence & Model Cards: statistical tests, Phase 13 experiments and the model/dataset cards.

Every number is read from reports/phase12_artifacts/, reports/phase13_artifacts/ and docs/. Nothing is computed live
except filtering and plotting. Frozen models and earlier results are unchanged.
"""
from __future__ import annotations

import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.config import COLORS, ROOT
from dashboard.components import charts, metric_cards as mc, status_indicators as si, tables

P12 = ROOT / 'reports' / 'phase12_artifacts'
P13 = ROOT / 'reports' / 'phase13_artifacts'
DOCS = ROOT / 'docs'


def _read(path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def forest(frame: pd.DataFrame, key: str) -> None:
    sig_col = [c for c in frame.columns if c.startswith('significant_holm')][0]
    f = frame.iloc[::-1]
    colors = [COLORS['NORMAL'] if s and e > 0 else (COLORS['ABNORMAL'] if s else '#9AA4B2') for s, e in zip(f[sig_col], f.estimate_a_minus_b)]
    fig = go.Figure(go.Scatter(x=f.estimate_a_minus_b, y=f.test_id, mode='markers', marker=dict(color=colors, size=9),
                               error_x=dict(type='data', symmetric=False, array=f.ci95_high - f.estimate_a_minus_b, arrayminus=f.estimate_a_minus_b - f.ci95_low, thickness=1),
                               customdata=f[['hypothesis', 'p_holm']].to_numpy(), hovertemplate='%{customdata[0]}<br>estimate %{x:.3f}<br>Holm p %{customdata[1]:.4f}<extra></extra>'))
    fig.add_vline(x=0, line=dict(color='#666', dash='dash'))
    fig.update_layout(height=max(320, 26 * len(f) + 80), xaxis_title='Estimate (system A minus system B) with 95% bootstrap CI', yaxis=dict(automargin=True), margin=dict(l=130))
    charts.show(st, fig, key=key)
    st.caption('Green: significant improvement after Holm correction. Red: significant deterioration. Grey: not significant at 0.05 after Holm.')


def tests_section() -> None:
    st.subheader('Pre-declared hypothesis tests')
    fams = {'Phase 12 (Experiments A-G, 27 tests)': P12 / 'hypothesis_tests.csv', 'Phase 13 (Experiments H-I, 16 tests)': P13 / 'hypothesis_tests_phase13.csv'}
    choice = st.selectbox('Test family', list(fams), key='ev_family')
    t = _read(fams[choice])
    if t is None:
        si.not_available(st, choice, 'Run the matching hypothesis_tests module.')
        return
    sig_col = [c for c in t.columns if c.startswith('significant_holm')][0]
    mc.cards(st, [('Tests', len(t), 'whole family'), ('Significant after Holm', int(t[sig_col].sum()), 'alpha 0.05'),
                  ('Not significant', int((~t[sig_col]).sum()), 'reported, not dropped')])
    only = st.toggle('Show only significant tests', value=False, key='ev_only')
    view = t[t[sig_col]] if only else t
    forest(view, key=f'ev_forest_{choice[:8]}')
    tables.show(st, view[['test_id', 'rq', 'hypothesis', 'estimate_a_minus_b', 'ci95_low', 'ci95_high', 'p_bootstrap', 'p_holm', sig_col, 'resampled_unit', 'n_units']])
    st.caption('Each family is corrected separately with Holm-Bonferroni. Paired bootstrap, 5000 resamples of independent units.')


def features_section() -> None:
    st.subheader('H. New feature families on UCI (fixed classifiers, Phase 5 outer folds)')
    s = _read(P13 / 'expH_feature_family_summary.csv')
    if s is None:
        si.not_available(st, 'Experiment H', 'Run python -m phase13.feature_families.')
        return
    alg = st.radio('Classifier', sorted(s.algorithm.unique()), horizontal=True, key='ev_h_alg')
    p = s[s.algorithm == alg].pivot_table(index='task', columns='feature_set', values='pooled_macro_f1_mean')
    fig = go.Figure()
    for fs in p.columns:
        fig.add_trace(go.Bar(x=p.index, y=p[fs], name=fs))
    fig.update_layout(barmode='group', height=380, yaxis=dict(title='Pooled macro F1 (mean of 5 repeats)', range=[0, 1]))
    charts.show(st, fig, key=f'ev_h_{alg}')
    tables.show(st, s[s.algorithm == alg])
    st.caption('All feature sets use the same fixed classifier and outer splits, so differences reflect the representation only. '
               'The Phase 5 nested result (tuned, auto-selected) is shown for reference and is unchanged.')


def ensemble_section() -> None:
    st.subheader('I. Soft-voting ensembles vs the served Phase 8A models')
    s = _read(P13 / 'expI_ensemble_summary.csv')
    if s is None:
        si.not_available(st, 'Experiment I', 'Run python -m phase13.ensembles.')
        return
    fig = go.Figure([go.Bar(x=s.task, y=s.served_test_macro_f1, name='Served (frozen)', marker_color='#4C9BE8'),
                     go.Bar(x=s.task, y=s.ensemble_test_macro_f1, name='Ensemble (research only)', marker_color='#F5A524')])
    fig.update_layout(barmode='group', height=360, yaxis=dict(title='Test macro F1', range=[0, 1]))
    charts.show(st, fig, key='ev_i')
    tables.show(st, s)
    st.caption('Ensemble members were chosen from the Phase 8A validation leaderboard and refitted on the training partition only. '
               'The served models are not replaced.')


def robustness_section() -> None:
    st.subheader('J. Robustness of served models to simulated input faults')
    nz, ls = _read(P13 / 'expJ_noise_robustness.csv'), _read(P13 / 'expJ_sensor_loss_summary.csv')
    if nz is None or ls is None:
        si.not_available(st, 'Experiment J', 'Run python -m phase13.robustness.')
        return
    fig = go.Figure()
    for task, g in nz.groupby('task'):
        fig.add_trace(go.Scatter(x=g.level, y=g.relative_retained, mode='lines+markers', name=task))
    fig.update_layout(height=360, xaxis_title='Gaussian noise level (multiples of training feature std)', yaxis=dict(title='Fraction of clean macro F1 retained', range=[0, 1.1]))
    charts.show(st, fig, key='ev_j')
    tables.show(st, ls)
    st.caption('Simulated stress test on the test partition only: a lost signal is replaced by the pipeline\'s training median. '
               'This is not a measurement of real sensor faults.')


def cards_section() -> None:
    st.subheader('Model and dataset cards')
    which = st.radio('Cards', ['Model cards', 'Dataset cards'], horizontal=True, key='ev_cards')
    path = DOCS / ('MODEL_CARDS.md' if which == 'Model cards' else 'DATASET_CARDS.md')
    if not path.exists():
        si.not_available(st, which, 'Run python -m phase11.model_cards.')
        return
    text = path.read_text(encoding='utf-8')
    parts = re.split(r'(?m)^## ', text)
    head, cards = parts[0], {p.splitlines()[0].strip(): '## ' + p for p in parts[1:]}
    pick = st.selectbox('Card', list(cards), key=f'ev_card_{which}')
    st.markdown(cards[pick])
    st.download_button(f'Download all {which.lower()} (Markdown)', text, file_name=path.name, key=f'ev_dl_{which}')


def render() -> None:
    mc.header(st, 'Evidence & Model Cards', 'Statistical tests, Phase 13 experiments and documentation for every served model and dataset.')
    mc.scope(st)
    tabs = st.tabs(['Hypothesis tests', 'H. Feature families', 'I. Ensembles', 'J. Robustness', 'Model & dataset cards'])
    with tabs[0]:
        tests_section()
    with tabs[1]:
        features_section()
    with tabs[2]:
        ensemble_section()
    with tabs[3]:
        robustness_section()
    with tabs[4]:
        cards_section()
