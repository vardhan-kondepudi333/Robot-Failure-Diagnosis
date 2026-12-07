"""Page 12 - Session prediction history and report export."""
from __future__ import annotations

import streamlit as st

from dashboard.components import metric_cards as mc, result_view, tables
from dashboard.services import history_service


def render() -> None:
    mc.header(st, 'Prediction History and Report Export', 'Predictions made in this browser session. Nothing is saved to disk unless you download it.')
    mc.scope(st, 'This history lists analyses of recorded or uploaded data run in this session. It is not live robot telemetry. No personal information is stored.')
    records = history_service.records(st.session_state)
    if not records:
        st.info('No predictions yet. Run one on Failure Classification, Health Monitoring, Anomaly Detection or Severity Assessment.')
        return
    full = history_service.frame(st.session_state)
    c1, c2, c3 = st.columns([1, 1, .6])
    datasets = c1.multiselect('Filter by dataset', sorted(full.dataset.unique()), key='ph_ds')
    platforms = c2.multiselect('Filter by robot platform', sorted(full.robot_platform.astype(str).unique()), key='ph_pf')
    if c3.button('Clear history', key='ph_clear'):
        history_service.clear(st.session_state)
        st.rerun()
    table = history_service.frame(st.session_state, datasets, platforms)
    mc.cards(st, [('Predictions shown', len(table), f'of {len(full)} in this session'), ('Datasets', table.dataset.nunique(), ''),
                  ('Abnormal results', int((table.status == 'ABNORMAL').sum()), 'status ABNORMAL'), ('Rejected inputs', int((table.input_validation == 'REJECTED').sum()), '')])
    st.write('')
    tables.show(st, table, 4)
    st.download_button('Export history to CSV', history_service.to_csv(table), file_name='prediction_history.csv', mime='text/csv', key='ph_export')
    if table.empty:
        return
    st.subheader('Individual prediction report')
    choice = st.selectbox('Prediction', table.prediction_id.tolist()[::-1], format_func=lambda p: f"{p} · {table.set_index('prediction_id').loc[p, 'dataset']} · {table.set_index('prediction_id').loc[p, 'task']} · {table.set_index('prediction_id').loc[p, 'status']}", key='ph_pick')
    record = history_service.get(st.session_state, choice)
    if record:
        result_view.outputs(st, record, key=f'ph_{choice}')
