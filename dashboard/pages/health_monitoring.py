"""Page 4 - Robot health monitoring: every supported output for one recorded input."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import config as C
from dashboard.components import charts, input_panel, metric_cards as mc, result_view, selectors, status_indicators as si, tables
from dashboard.services import history_service, model_service, prediction_service, registry_service as reg
from dashboard.services.validation_service import PreparedInput

# ME-AD official tasks use different operation families, so one task's cycle is never scored by another task's detector.
SINGLE_TASK_DATASETS = ('additional_dataset_05',)


def companion_tasks(dataset: reg.DatasetInfo, task: reg.TaskInfo) -> list[reg.TaskInfo]:
    """Other tasks of the same dataset that share the exact feature schema of the input."""
    if dataset.dataset_id in SINGLE_TASK_DATASETS or dataset.dataset_id in (reg.UCI, reg.HANDOVER):
        return []
    try:
        base = model_service.feature_names(dataset.dataset_id, task.task)
    except Exception:  # noqa: BLE001
        return []
    out = []
    for other in dataset.tasks:
        if other.task == task.task:
            continue
        try:
            if model_service.feature_names(dataset.dataset_id, other.task) == base:
                out.append(other)
        except Exception:  # noqa: BLE001
            continue
    return out


def _row(output: str, status: str, value: str, source: str) -> dict:
    return {'output': output, 'status': status, 'value': value, 'source': source}


def output_table(records: list[dict]) -> pd.DataFrame:
    rows = []
    classifier = next((r for r in records if r['task_type'] == 'classification'), None)
    detector = next((r for r in records if r.get('anomaly')), None)
    if classifier:
        ok = classifier['health_status'] not in (C.UNSUPPORTED_INPUT, C.MODEL_UNAVAILABLE)
        rows.append(_row('1. Failure classification', classifier['health_status'] if ok else classifier['health_status'],
                         reg.display_class(classifier['dataset_id'], classifier['task'], classifier['predicted_category']) if ok else '-', f"{classifier['task']} · {classifier['model_id']}"))
    else:
        rows.append(_row('1. Failure classification', C.NOT_EVALUATED, '-', 'No classification model for this input'))
    if detector:
        a = detector['anomaly']
        rows.append(_row('2. Normal or abnormal status', detector['anomaly_status'], 'abnormal' if a['is_anomaly'] else 'normal', f"{detector['task']} · {a['detector']}"))
        rows.append(_row('3. Anomaly score', detector['anomaly_status'], f"{a['score']:.4f} (threshold {a['threshold']:.4f})", 'higher is more anomalous; dataset-relative'))
    else:
        rows.append(_row('2. Normal or abnormal status', classifier['health_status'] if classifier and classifier['health_status'] in (C.NORMAL, C.ABNORMAL, C.WARNING) else C.NOT_EVALUATED,
                         'from classifier' if classifier else '-', 'no validated anomaly detector for this input'))
        rows.append(_row('3. Anomaly score', C.NOT_EVALUATED, '-', 'no validated anomaly detector for this input'))
    severity = next((r['severity'] for r in records if r.get('severity')), None)
    rows.append(_row('4. Experimental severity index', 'EXPERIMENTAL' if severity else C.NOT_AVAILABLE, f"{severity['index']:.3f} ({severity['description']})" if severity else '-',
                     'UCI index only' if severity else 'severity is not supported for this dataset'))
    main = records[0]
    feats = ', '.join(f['name'] for f in main['important_features'][:3]) or '-'
    rows.append(_row('5. Important sensor features', 'AVAILABLE' if main['important_features'] else C.NOT_EVALUATED, feats, 'local occlusion explanation'))
    rows.append(_row('6. Prediction confidence', 'AVAILABLE' if classifier and classifier['confidence'] is not None else C.NOT_EVALUATED,
                     f"{classifier['confidence']:.3f}" if classifier and classifier['confidence'] is not None else '-', 'uncalibrated classifier probability'))
    rows.append(_row('7. Model information', 'AVAILABLE', '; '.join(str(r['model_id']) for r in records), 'registry model identifiers'))
    rows.append(_row('8. Input validation status', main['input_validation'], main['input_validation'], main['input_method']))
    return pd.DataFrame(rows)


def render() -> None:
    mc.header(st, 'Robot Health Monitoring', 'All validated outputs for one recorded robot execution, each labelled by the model that supports it.')
    mc.scope(st, 'The system analyses recorded robot executions and does not predict future failures. '
                 'No combined health percentage is shown, because no unified health score has been scientifically validated.')
    dataset, task, platform = selectors.choose(st, 'hm')
    if dataset is None:
        return
    companions = companion_tasks(dataset, task)
    if companions:
        st.caption('This input will also be scored by: ' + ', '.join(f'{t.task} ({t.task_type.replace("_", " ")})' for t in companions) + ' - same dataset, same feature schema.')
    elif dataset.dataset_id in SINGLE_TASK_DATASETS:
        st.caption('ME-AD official tasks use different operation families; only the selected task is scored.')
    prepared, rejected = input_panel.render(st, dataset, task, platform, 'hm')
    key = 'hm_last'
    if rejected is not None:
        st.session_state[key] = [rejected]
    elif prepared is not None and len(prepared.observations) > 1:
        st.info(f'{len(prepared.observations)} observations were provided. Health monitoring shows one observation at a time; the first one is used. Use Failure Classification for batches.')
        prepared = PreparedInput(prepared.dataset_id, prepared.task, prepared.observations[:1], prepared.row_labels[:1], prepared.report, prepared.platform, prepared.signal_preview)
    if prepared is not None and st.button('Run health monitoring', type='primary', key='hm_run'):
        with st.spinner('Running every supported model for this input...'):
            records = prediction_service.run(prepared)
            for other in companions:
                twin = PreparedInput(prepared.dataset_id, other.task, prepared.observations, prepared.row_labels, prepared.report, prepared.platform)
                records += prediction_service.run(twin)
        history_service.add(st.session_state, records)
        st.session_state[key] = records
    records = [r for r in st.session_state.get(key, []) if r['dataset_id'] == dataset.dataset_id]
    if not records:
        return
    st.divider()
    main = records[0]
    si.banner(st, 'Status of the selected task', main['health_status'], main['status_reason'])
    st.subheader('Monitoring outputs')
    table = output_table(records)
    tables.show(st, table)
    for r in records:
        with st.expander(f"{r['task']} - {r['task_title']}  ·  {r['health_status']}", expanded=False):
            result_view.outputs(st, r, key=f"hm_{r['prediction_id']}")
    if main.get('anomaly'):
        charts.show(st, charts.gauge(main['anomaly']['score'], main['anomaly']['threshold'], 'Anomaly score vs decision threshold'), key='hm_gauge')
