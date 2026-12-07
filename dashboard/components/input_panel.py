"""Input methods shared by the prediction pages.

A. CSV upload  B. Manual entry  C. Demonstration sample  D. Permitted stored record.
Every method returns a validated PreparedInput or shows a clear error. Nothing is executed from uploads.
"""
from __future__ import annotations

import pandas as pd

from dashboard import config as C
from dashboard.components import status_indicators as si
from dashboard.services import data_service, model_service, registry_service as reg, validation_service as vs
from dashboard.services.prediction_service import rejected_record, with_handover_task

METHODS = ('C. Demonstration sample', 'D. Permitted stored record', 'A. CSV upload', 'B. Manual entry')
HANDOVER_CODES = {'R2H': 'robot to human handover', 'H2R': 'human to robot handover'}


def _record_caption(row) -> str:
    return f"{row['record_id']}  ·  {row['record_label']}  ·  {row['partition']}"


def _handover_code(task_text: str) -> str:
    return 'R2H' if task_text == 'robot to human handover' else 'H2R'


def render(st, dataset: reg.DatasetInfo, task: reg.TaskInfo, platform: str, key: str):
    """Return (prepared_input | None, rejected_record | None)."""
    method = st.radio('Input method', METHODS, horizontal=True, key=f'{key}_method')
    try:
        features = model_service.feature_names(dataset.dataset_id, task.task)
    except Exception as exc:  # noqa: BLE001
        si.banner(st, 'Model', C.MODEL_UNAVAILABLE, str(exc))
        return None, None
    st.caption(f'Expected input: {dataset.input_kind}')
    try:
        if method.startswith('C') or method.startswith('D'):
            return _stored(st, dataset, task, platform, key, features, demo=method.startswith('C'))
        if method.startswith('A'):
            return _upload(st, dataset, task, platform, key, features)
        return _manual(st, dataset, task, platform, key, features)
    except vs.InputRejected as exc:
        return None, rejected_record(dataset.dataset_id, task.task, platform, method[3:], exc.report, str(exc))


def _stored(st, dataset, task, platform, key, features, demo: bool):
    try:
        table = data_service.demo_records(dataset.dataset_id, task.task) if demo else data_service.records(dataset.dataset_id, task.task)
    except FileNotFoundError as exc:
        si.not_available(st, 'Stored records', str(exc))
        return None, None
    if dataset.dataset_id == reg.HANDOVER:
        table = table[table.robot == platform]
        if table.empty:
            st.info(f'No demonstration trial is available for {platform}. Choose the other platform or upload a CSV.')
            return None, None
    if table.empty:
        st.info('No permitted training or validation record exists for this task.')
        return None, None
    note = ('Demonstration samples: one record per class, preferring validation records.' if demo else
            f'{len(table)} permitted records (training and validation partitions only; test records are never offered).')
    st.caption(note + ' Records used to fit a model only demonstrate the output; they are not evidence of accuracy.')
    rows = table.reset_index(drop=True)
    if len(rows) > 2000:
        rows = rows.head(2000)
        st.caption('Showing the first 2000 permitted records.')
    choice = st.selectbox('Record', range(len(rows)), format_func=lambda i: _record_caption(rows.iloc[i]), key=f'{key}_rec_{dataset.dataset_id}_{task.task}_{demo}')
    row = rows.iloc[choice]
    observation = data_service.observation(dataset.dataset_id, task.task, row['record_id'], features)
    label = f"{row['record_id']} ({row['partition']}, recorded label: {row['record_label']})"
    source = 'Demonstration sample' if demo else 'Permitted stored record'
    prepared = vs.prepare_record(dataset.dataset_id, task.task, platform, observation, label, source, features)
    if dataset.dataset_id == reg.HANDOVER:
        prepared.observations = [with_handover_task(o, _handover_code(row['task'])) for o in prepared.observations]
        st.caption(f"Handover type from the trial metadata: {row['task']}.")
    return prepared, None


def _upload(st, dataset, task, platform, key, features):
    handover_code = None
    if dataset.dataset_id == reg.HANDOVER:
        handover_code = st.selectbox('Handover type', list(HANDOVER_CODES), format_func=lambda c: f'{c} - {HANDOVER_CODES[c]}', key=f'{key}_hcode')
    upload = st.file_uploader(f'CSV file (max {C.MAX_UPLOAD_MB:.0f} MB)', type=['csv', 'txt'], key=f'{key}_upload_{dataset.dataset_id}_{task.task}')
    with st.expander('Accepted CSV formats and templates'):
        st.markdown(_format_help(dataset.dataset_id, features))
        template = _template(dataset.dataset_id, task.task, features)
        if template is not None:
            st.download_button('Download a CSV template (header only)', template.to_csv(index=False).encode(), file_name=f'{dataset.dataset_id}_{task.task}_template.csv', key=f'{key}_tpl')
    if upload is None:
        return None, None
    prepared = vs.prepare_upload(dataset.dataset_id, task.task, platform, upload.name, upload.getvalue(), features)
    if handover_code:
        prepared.observations = [with_handover_task(o, handover_code) for o in prepared.observations]
    prepared.row_labels = [f'{upload.name}: {r}' for r in prepared.row_labels]
    return prepared, None


def _manual(st, dataset, task, platform, key, features):
    if dataset.dataset_id == reg.HANDOVER:
        si.not_available(st, 'Manual entry', 'Manual entry is not appropriate for Handover recordings, which contain thousands of time-stamped wrench samples. Upload a CSV or choose a demonstration trial.')
        return None, None
    demo = data_service.demo_records(dataset.dataset_id, task.task)
    start = data_service.observation(dataset.dataset_id, task.task, demo.iloc[0]['record_id'], features)
    st.caption(f"The editor starts from demonstration record {demo.iloc[0]['record_id']} (recorded label {demo.iloc[0]['record_label']}). Edit any value, then run the model.")
    if dataset.dataset_id == reg.UCI:
        grid = pd.DataFrame(start, columns=list(vs.UCI_CHANNELS))
        grid.index = [f't{i + 1}' for i in range(15)]
        edited = st.data_editor(grid, key=f'{key}_grid_{task.task}', num_rows='fixed')
        prepared = vs.prepare_manual(dataset.dataset_id, task.task, platform, edited.reset_index(drop=True))
    else:
        grid = pd.DataFrame({'feature': features, 'value': [start[f] for f in features]})
        edited = st.data_editor(grid, key=f'{key}_feat_{dataset.dataset_id}_{task.task}', num_rows='fixed', disabled=['feature'], height=360)
        row = pd.DataFrame([dict(zip(edited['feature'], edited['value']))])
        prepared = vs.prepare_manual(dataset.dataset_id, task.task, platform, row, features)
    prepared.row_labels = ['manual entry']
    return prepared, None


def _template(dataset_id, task, features):
    if dataset_id == reg.UCI:
        return pd.DataFrame(columns=list(vs.UCI_CHANNELS))
    if dataset_id == reg.HANDOVER:
        return pd.DataFrame(columns=list(vs.HANDOVER_COLUMNS))
    return pd.DataFrame(columns=features)


def _format_help(dataset_id: str, features: list[str]) -> str:
    if dataset_id == reg.UCI:
        return ('* **15 rows x 6 columns** with header `Fx,Fy,Fz,Tx,Ty,Tz` (or no header, in that order), **or** one row of 90 values.\n'
                '* Values are uncalibrated sensor counts, exactly as in the UCI files.')
    if dataset_id == reg.HANDOVER:
        return ('* Columns `timestamp_s,Fx,Fy,Fz,Tx,Ty,Tz`, one row per sample, timestamps in seconds and never decreasing.\n'
                '* At least 0.5 s of data. The recording is resampled to 100 Hz by the Phase 7 feature extraction.')
    lines = [f'* **Feature rows:** a header naming all {len(features)} registered features (extra metadata columns are ignored), one row per observation, '
             f'at most {C.MAX_BATCH_ROWS} rows. Headerless files are rejected because feature order cannot be verified.']
    if dataset_id == 'additional_dataset_01':
        lines.append('* **Raw UR3 rows:** columns `Current_J0..J5, Speed_J0..J5, Tool_current` in source units; rolling features are computed with the Phase 8A UR3 preprocessing.')
    if dataset_id == 'additional_dataset_03':
        lines.append('* **Raw KUKA window:** 1024 rows with columns `joint1..joint7` (external joint torque, Nm).')
    lines.append(f"* First features: `{', '.join(features[:6])}` ...")
    return '\n'.join(lines)
