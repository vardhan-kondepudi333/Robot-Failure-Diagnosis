"""Page 6 - Experimental severity assessment (UCI only)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from dashboard import config as C
from dashboard.components import charts, input_panel, metric_cards as mc, status_indicators as si, tables
from dashboard.services import history_service, model_service, prediction_service, registry_service as reg
from dashboard.services.prediction_service import SEVERITY_FORMULA

CATEGORY_RULE = ('Severity category is relative to the selected task\'s normal reference records: "Within normal reference range" (at or below their 95th percentile), '
                 '"Upper tail of normal reference range" (above the 95th percentile, at most the maximum) or "Above all normal reference records".')


def render() -> None:
    mc.header(st, 'Experimental Severity Assessment', 'Experimental Abnormality Severity Index - UCI Robot Execution Failures only.')
    mc.scope(st, 'The index is dimensionless and computed from uncalibrated sensor counts. It is not physical damage, force, energy or remaining useful life.')
    st.subheader('Availability by dataset')
    rows = [{'dataset': d.name, 'severity assessment': 'EXPERIMENTAL (Phase 5 index)' if d.dataset_id == reg.UCI else C.NOT_AVAILABLE,
             'reason': 'Index defined on 15 x 6 force/torque windows; ordinal trend checked in Phase 5 reanalysis.' if d.dataset_id == reg.UCI else
             'No severity labels or validated severity calculation exist for this dataset. The UCI formula is not applied to other sensors.'} for d in reg.datasets()]
    tables.show(st, pd.DataFrame(rows))
    dataset = reg.dataset(reg.UCI)
    with st.expander('Formula and calculation', expanded=True):
        st.code(SEVERITY_FORMULA, language='text')
        st.markdown('- Constants 60, 50000 and 15 and weights 0.4/0.3/0.3 are kept from the original index for traceability; they have **no documented derivation or physical calibration**.\n'
                    f'- {CATEGORY_RULE}\n- In LP3 the torque term contributes about three quarters of the index (Phase 5 severity reanalysis).')
    st.subheader('Assess a recorded UCI window')
    tasks = [t for t in dataset.tasks]
    task_id = st.selectbox('UCI task (selects the normal reference)', [t.task for t in tasks], format_func=lambda t: reg.task(reg.UCI, t).title, key='sv_task')
    task = reg.task(reg.UCI, task_id)
    prepared, rejected = input_panel.render(st, dataset, task, dataset.platforms[0], 'sv')
    if rejected is not None:
        si.banner(st, 'Input', C.UNSUPPORTED_INPUT, rejected['status_reason'])
        return
    if prepared is None:
        return
    if st.button('Calculate severity index', type='primary', key='sv_run'):
        records = prediction_service.run(prepared)
        history_service.add(st.session_state, records)
        st.session_state['sv_last'] = records[0]
    record = st.session_state.get('sv_last')
    if not record or record['task'] != task_id or not record.get('severity'):
        if record and record['task'] == task_id:
            si.banner(st, 'Severity', record['health_status'], record['status_reason'])
        return
    s = record['severity']
    st.divider()
    mc.cards(st, [('Experimental severity index', mc.fmt(s['index']), 'dimensionless'), ('Severity category', s['description'], 'relative to normal reference'),
                  ('Normal reference percentile', f"{s['reference_percentile']:.0f}th", f'{task_id} normal training records'),
                  ('Predicted category', record['predicted_category'], 'Phase 5 classifier')])
    st.write('')
    comp = s['components']
    left, right = st.columns(2)
    with left:
        terms = pd.DataFrame({'term': ['0.4 x peak force / 60', '0.3 x sum squared force / 50000', '0.3 x peak torque / 15'], 'value': [comp['force_term'], comp['squared_force_term'], comp['torque_term']]})
        fig = charts.importance_bar(terms, 'term', 'value', 'Contribution of each term to the index', top=3, x_title='Index units')
        charts.show(st, fig, key='sv_terms')
        tables.key_values(st, {'Peak resultant force (counts)': f"{comp['peak_force_counts']:.2f}", 'Sum of squared resultant force (counts^2)': f"{comp['sum_squared_force_counts2']:.1f}",
                               'Peak resultant torque (counts)': f"{comp['peak_torque_counts']:.2f}"}, 'Contributing sensor measurements')
    with right:
        bundle = model_service.load_bundle(reg.UCI, task_id)
        reference = np.asarray(bundle['severity_normal_reference'], dtype=float)
        charts.show(st, charts.distribution_with_marker(reference, s['index'], f'{task_id} normal reference records ({len(reference)})', 'Experimental severity index'), key='sv_ref')
    st.markdown('**Known limitations**')
    st.markdown('- Uncalibrated sensor counts; the index cannot be expressed in physical units.\n- Group means are not strictly increasing across LP3 position classes (bootstrap probability 0.427); medians are.\n'
                '- The index separates normal from abnormal windows but is not a validated damage scale.\n- Remaining useful life cannot be estimated from these post-failure windows.')
