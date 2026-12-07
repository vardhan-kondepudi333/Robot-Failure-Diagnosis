"""Page 3 - Robot failure classification."""
from __future__ import annotations

import streamlit as st

from dashboard.components import input_panel, metric_cards as mc, result_view, selectors
from dashboard.services import history_service, prediction_service


def render() -> None:
    mc.header(st, 'Robot Failure Classification', 'Diagnose a recorded execution with the validated classifier registered for the selected task.')
    mc.scope(st)
    dataset, task, platform = selectors.choose(st, 'fp', task_types=('classification',))
    if dataset is None:
        return
    prepared, rejected = input_panel.render(st, dataset, task, platform, 'fp')
    key = 'fp_last'
    if rejected is not None:
        st.session_state[key] = [rejected]  # shown, but not stored as a prediction
    elif prepared is not None:
        n = len(prepared.observations)
        if st.button(f'Run classification ({n} observation{"s" if n > 1 else ""})', type='primary', key='fp_run'):
            with st.spinner('Validating input and running the frozen model...'):
                records = prediction_service.run(prepared)
            history_service.add(st.session_state, records)
            st.session_state[key] = records
    records = [r for r in st.session_state.get(key, []) if r['dataset_id'] == dataset.dataset_id and r['task'] == task.task]
    if not records:
        return
    st.divider()
    if len(records) > 1:
        st.subheader(f'Batch result: {len(records)} observations')
        result_view.summary_table(st, records)
        index = st.selectbox('Show details for', range(len(records)), format_func=lambda i: records[i]['input_label'], key='fp_detail')
    else:
        index = 0
    result_view.outputs(st, records[index], key=f"fp_{records[index]['prediction_id']}")
