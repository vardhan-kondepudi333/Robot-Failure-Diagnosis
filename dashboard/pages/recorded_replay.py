"""Phase 11 page - Recorded replay: step through a recorded UR3 CobotOps cycle row by row, as if it were arriving now.

This is a replay of recorded validation data through the frozen models. It is not connected to a robot.
Test cycles are never offered here; their event-level results are shown as a table from Phase 11 Experiment E.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.config import COLORS, ROOT
from dashboard.components import charts, metric_cards as mc, status_indicators as si, tables
from dashboard.services import model_service

UR3 = 'additional_dataset_01'
METRICS = ROOT / 'reports' / 'phase11_artifacts' / 'expE_ur3_replay_event_metrics.csv'
LABELS = {'grip_lost': 'Grip lost', 'protective_stop': 'Protective stop', 'abnormal_state': 'Abnormal state (detector)'}
TRUTH = {'grip_lost': 'grip_lost', 'protective_stop': 'protective_stop', 'abnormal_state': 'is_anomaly'}


@st.cache_data(show_spinner=False)
def validation_cycles() -> pd.DataFrame:
    frame = pd.read_csv(ROOT / 'data' / 'processed' / UR3 / 'features.csv')
    frame = frame[frame.partition == 'val'].copy()  # test cycles are never replayed here
    frame['t'] = (pd.to_datetime(frame.Timestamp, format='mixed', utc=True) - pd.Timestamp('1970-01-01', tz='UTC')).dt.total_seconds()
    return frame.sort_values(['cycle', 't'])


@st.cache_data(show_spinner=False)
def replay_predictions(cycle: int) -> pd.DataFrame:
    """Run the three frozen UR3 models (SHA-verified through model_service) on every row of one cycle."""
    g = validation_cycles()
    g = g[g.cycle == cycle].copy()
    for task in ('grip_lost', 'protective_stop'):
        b = model_service.load_bundle(UR3, task)
        g[f'pred_{task}'] = (b['pipeline'].predict(g[b['features']].to_numpy(dtype=np.float32)).astype(int) == 1).astype(int)
    b = model_service.load_bundle(UR3, 'abnormal_state')
    g['score_abnormal_state'] = -b['detector'].score_samples(b['preprocessor'].transform(g[b['features']].to_numpy(dtype=np.float32)))
    g['threshold_abnormal_state'] = float(b['threshold'])
    g['pred_abnormal_state'] = (g.score_abnormal_state > b['threshold']).astype(int)
    g['seconds'] = g.t - g.t.iloc[0]
    return g


def events(g: pd.DataFrame, task: str) -> pd.DataFrame:
    y, p, s = g[TRUTH[task]].astype(int).to_numpy(), g[f'pred_{task}'].to_numpy(), g.seconds.to_numpy()
    d = np.diff(np.r_[0, y, 0])
    rows = []
    for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        hit = np.where(p[a:b] == 1)[0]
        rows.append({'event': LABELS[task], 'onset (s)': round(float(s[a]), 1), 'duration (rows)': int(b - a), 'detected': bool(len(hit)),
                     'latency (s)': round(float(s[a + hit[0]] - s[a]), 1) if len(hit) else None})
    return pd.DataFrame(rows)


def timeline(g: pd.DataFrame, upto: int) -> go.Figure:
    h = g.iloc[:upto]
    fig = go.Figure()
    for i, task in enumerate(('grip_lost', 'protective_stop', 'abnormal_state')):
        base = 2.4 * (2 - i)
        fig.add_trace(go.Scatter(x=h.seconds, y=base + h[TRUTH[task]].astype(int) * 0.9, mode='lines', line=dict(shape='hv', color=COLORS['text']), name=f'{LABELS[task]}: recorded label'))
        fig.add_trace(go.Scatter(x=h.seconds, y=base + 1.05 + h[f'pred_{task}'] * 0.9, mode='lines', line=dict(shape='hv', color=COLORS['ABNORMAL']), name=f'{LABELS[task]}: model output'))
    fig.update_yaxes(automargin=True)
    fig.update_layout(margin=dict(l=130), title='Replay timeline: recorded labels (lower line) and model outputs (upper line) per event type', height=420,
                      yaxis=dict(tickvals=[0.9, 3.3, 5.7], ticktext=['Abnormal state', 'Protective stop', 'Grip lost']), xaxis=dict(title='Seconds since cycle start'), showlegend=False)
    return fig


def render() -> None:
    mc.header(st, 'Recorded Replay', 'Replays a recorded UR3 CobotOps validation cycle through the frozen models, one row (about one second) at a time.')
    si.banner(st, 'Replay mode', 'NOT LIVE', 'This replays recorded data. The system is not connected to a robot and does not forecast future failures.', tone='WARNING')
    data = validation_cycles()
    cycles = sorted(data.cycle.unique())
    with_events = [c for c in cycles if data[data.cycle == c][['grip_lost', 'protective_stop']].to_numpy().sum() > 0]
    c1, c2 = st.columns([2, 1])
    cycle = c1.selectbox('Validation cycle', cycles, index=cycles.index(with_events[0]) if with_events else 0,
                         format_func=lambda c: f'cycle {c}' + (' (contains grip-lost or protective-stop events)' if c in with_events else ''), key='rp_cycle')
    g = replay_predictions(int(cycle))
    speed = c2.select_slider('Replay speed', options=['1x', '5x', '20x', 'instant'], value='20x', key='rp_speed')
    upto = st.slider('Replay position (rows)', 1, len(g), len(g), key='rp_pos')
    chart = st.empty()
    if st.button('Play replay from the start', key='rp_play'):
        delay = {'1x': 1.0, '5x': 0.2, '20x': 0.05, 'instant': 0.0}[speed]
        for i in range(1, len(g) + 1):
            chart.plotly_chart(timeline(g, i), use_container_width=True, theme=None, key=f'rp_anim_{i}')
            if delay:
                time.sleep(delay)
        upto = len(g)
    else:
        chart.plotly_chart(timeline(g, upto), use_container_width=True, theme=None, key='rp_static')
    row = g.iloc[upto - 1]
    mc.cards(st, [('Time in cycle', f'{row.seconds:.0f} s', f'row {upto} of {len(g)}'),
                  ('Grip lost', 'ALERT' if row.pred_grip_lost else 'no alert', f'recorded label {int(row.grip_lost)}'),
                  ('Protective stop', 'ALERT' if row.pred_protective_stop else 'no alert', f'recorded label {int(row.protective_stop)}'),
                  ('Abnormal-state score', mc.fmt(row.score_abnormal_state, 4), f'threshold {row.threshold_abnormal_state:.4f}')])
    ev = pd.concat([events(g.iloc[:upto], t) for t in ('grip_lost', 'protective_stop', 'abnormal_state')], ignore_index=True)
    st.subheader('Events in this cycle so far')
    if ev.empty:
        st.info('No recorded events up to this position.')
    else:
        tables.show(st, ev)
    st.subheader('Event-level results over all cycles (Phase 11 Experiment E)')
    if METRICS.exists():
        tables.show(st, pd.read_csv(METRICS))
        st.caption('Event recall: share of recorded events with at least one model alert during the event. Latency: seconds from event onset to the first alert. '
                   'False alarms: alert runs that do not overlap any recorded event, per hour of replayed time. Test cycles were only scored, never tuned on.')
    else:
        si.not_available(st, 'Event-level results', 'Run python -m phase11.ur3_replay to create them.')
    _ = charts
