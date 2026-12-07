"""Page 2 - Dataset and robot selection."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import config as C
from dashboard.components import metric_cards as mc, selectors, status_indicators as si, tables
from dashboard.services import model_service, registry_service as reg


def render() -> None:
    mc.header(st, 'Dataset and Robot Selection', 'Choices are read from the Phase 8A registry. The selection is shared with the prediction pages.')
    selection = selectors.current(st.session_state)
    datasets = reg.datasets()
    ids = [d.dataset_id for d in datasets]
    c1, c2 = st.columns([1.2, 1])
    dataset_id = c1.selectbox('1. Dataset', ids, index=ids.index(selection['dataset_id']) if selection['dataset_id'] in ids else 0, format_func=lambda i: reg.dataset(i).name, key='sel_ds')
    dataset = reg.dataset(dataset_id)
    platform = c2.selectbox('2. Robot platform', dataset.platforms, index=dataset.platforms.index(selection['platform']) if selection.get('platform') in dataset.platforms else 0, key=f'sel_pf_{dataset_id}')
    classifiers = [t for t in dataset.tasks if t.task_type == 'classification']
    detectors = [t for t in dataset.tasks if t.task_type == 'anomaly_detection']
    c3, c4, c5 = st.columns([1.4, 1, 1])
    task_ids = [t.task for t in dataset.tasks]
    task_id = c3.selectbox('3. Monitoring task', task_ids, index=task_ids.index(selection['task']) if selection.get('task') in task_ids else 0, format_func=lambda t: reg.task(dataset_id, t).title, key=f'sel_task_{dataset_id}')
    task = reg.task(dataset_id, task_id)
    if task.task_type == 'classification':
        c4.selectbox('4. Failure classification model', [task.model_id], key=f'sel_model_{dataset_id}_{task_id}', help='Exactly one validated model is registered per task. No fallback model exists.')
    else:
        c4.selectbox('4. Failure classification model', ['MODEL NOT AVAILABLE for an anomaly task'], disabled=True, key=f'sel_model_na_{dataset_id}_{task_id}')
    detector_options = [t.task for t in detectors]
    if dataset_id == reg.UCI and task_id in reg.UCI_VALIDATED_ANOMALY_TASKS:
        detector_options = [f'{task_id}: Phase 5 Isolation Forest']
    detector = c5.selectbox('5. Anomaly detector', detector_options or ['MODEL NOT AVAILABLE'], disabled=not detector_options, key=f'sel_det_{dataset_id}_{task_id}',
                            format_func=lambda t: f'{reg.task(dataset_id, t).algorithm} - {reg.task(dataset_id, t).title}' if t in [d.task for d in detectors] else t)
    selectors.remember(st.session_state, dataset_id=dataset_id, platform=platform, task=task_id, detector_task=detector if detector_options else None)

    status = model_service.model_status(dataset_id, task_id)
    if status['status'] == model_service.AVAILABLE:
        si.banner(st, 'Model for the selected task', 'NORMAL', f"MODEL AVAILABLE - {status['message']}")
    else:
        si.banner(st, 'Model for the selected task', C.MODEL_UNAVAILABLE, f"MODEL NOT AVAILABLE - {status['message']}")
    st.success(f'Selection saved: {dataset.name} / {platform} / {task.title}. Open Failure Classification, Health Monitoring or Anomaly Detection to run it.')

    left, right = st.columns(2)
    with left:
        tables.key_values(st, {'Dataset identifier': dataset_id, 'Robot platform(s)': dataset.robot_platform, 'Sensor modalities': ', '.join(dataset.sensor_modalities),
                               'Sensor format': dataset.sensor_format, 'Input schema': dataset.input_kind, 'Preprocessing module': dataset.preprocessing_module,
                               'Feature schema': dataset.feature_schema, 'Usable observations': dataset.usable_observations, 'License': dataset.license}, 'Dataset schema')
    with right:
        details = model_service.model_details(dataset_id, task_id)
        tables.key_values(st, details, 'Model and label mapping')
    st.subheader('Supported prediction tasks for this dataset')
    rows = []
    for t in dataset.tasks:
        s = model_service.model_status(dataset_id, t.task)
        rows.append({'task': t.task, 'title': t.title, 'type': t.task_type, 'dashboard group': t.group, 'model': t.model_id, 'algorithm': t.algorithm,
                     'model status': s['status'] if s['status'] == model_service.AVAILABLE else f"MODEL NOT AVAILABLE ({s['status']})", 'validation': t.validation_method})
    tables.show(st, pd.DataFrame(rows))
    if dataset.tasks and task.classes:
        st.caption('Label mapping: ' + ', '.join(f'{c} = {reg.display_class(dataset_id, task_id, c)}' for c in task.classes))
    try:
        features = model_service.feature_names(dataset_id, task_id)
        with st.expander(f'Feature schema: {len(features)} model features in registered order'):
            st.dataframe(pd.DataFrame({'position': range(1, len(features) + 1), 'feature': features}), hide_index=True, height=300)
    except Exception as exc:  # noqa: BLE001
        st.warning(f'Feature schema unavailable: {exc}')
    if dataset.not_supported:
        with st.expander('Not supported by this dataset'):
            for k, v in dataset.not_supported.items():
                st.markdown(f'- **{k.replace("_", " ")}**: {v}')
