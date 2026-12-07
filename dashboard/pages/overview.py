"""Page 1 - System overview."""
from __future__ import annotations

from html import escape

import streamlit as st

from dashboard import config as C
from dashboard.components import metric_cards as mc, status_indicators as si
from dashboard.services import history_service, model_service, registry_service as reg


def _dataset_card(d: reg.DatasetInfo) -> str:
    statuses = [model_service.model_status(d.dataset_id, t.task)['status'] for t in d.tasks]
    ok = sum(s == model_service.AVAILABLE for s in statuses)
    model_badge = si.badge(C.NORMAL if ok == len(statuses) else C.MODEL_UNAVAILABLE).replace(C.NORMAL, f'{ok}/{len(statuses)} MODELS AVAILABLE').replace(C.MODEL_UNAVAILABLE, f'{ok}/{len(statuses)} MODELS AVAILABLE')
    tasks = ''.join(f'<div class="row">• {escape(t.title)} <span style="color:#8B98A9">({escape(t.task_type.replace("_", " "))})</span></div>' for t in d.tasks)
    cats = ', '.join(d.failure_categories) if d.failure_categories else '-'
    return (f'<div class="rhm-ds"><div class="name">{escape(d.name)}</div><div class="meta">{escape(d.robot_platform)}</div>'
            f'<div class="row"><b>Sensors:</b> {escape(", ".join(d.sensor_modalities))}</div>'
            f'<div class="row"><b>Usable observations:</b> {d.usable_observations if d.usable_observations is not None else "-"}</div>'
            f'<div class="row"><b>Failure categories:</b> {escape(cats)}</div>'
            f'<div class="row" style="margin-top:.35rem"><b>Prediction tasks:</b></div>{tasks}<div style="margin-top:.45rem">{model_badge}</div></div>')


def render() -> None:
    mc.header(st, C.APP_NAME, C.APP_SUBTITLE)
    mc.scope(st, C.SCOPE_STATEMENT + ' All figures below are read from the Phase 8A dataset registry and saved model files.')
    try:
        s = reg.summary()
    except Exception as exc:  # noqa: BLE001
        st.error(f'The dataset registry could not be loaded: {exc}')
        return
    available = sum(model_service.model_status(t.dataset_id, t.task)['status'] == model_service.AVAILABLE for t in reg.all_tasks())
    mc.cards(st, [
        ('Integrated datasets', s['datasets'], 'status INTEGRATED in the registry'),
        ('Robot platforms', s['named_platforms'], f"named platforms, plus {s['unnamed_platform_datasets']} dataset with an unnamed platform"),
        ('Trained models', s['classification_models'] + s['registry_detectors'], f"{available} of {s['tasks']} registered task models verified"),
        ('Prediction tasks', s['tasks'], 'registered dataset-task pairs'),
    ])
    st.write('')
    mc.cards(st, [
        ('Anomaly detectors', s['registry_detectors'] + s['uci_detectors'], f"{s['registry_detectors']} Phase 8A + {s['uci_detectors']} Phase 5 (UCI)"),
        ('Severity modules', s['severity_modules'], 'experimental index, UCI only'),
        ('Classification models', s['classification_models'], 'one per classification task'),
        ('Predictions this session', history_service.count(st.session_state), 'session only, not stored'),
    ])
    st.write('')
    st.subheader('Integrated datasets by monitoring task')
    datasets = reg.datasets()
    tabs = st.tabs(list(reg.GROUPS))
    for tab, group in zip(tabs, reg.GROUPS):
        with tab:
            members = [d for d in datasets if any(t.group == group for t in d.tasks)]
            if not members:
                st.info('No integrated dataset in this group.')
                continue
            cols = st.columns(min(3, len(members)))
            for i, d in enumerate(members):
                cols[i % len(cols)].markdown(_dataset_card(d), unsafe_allow_html=True)
    with st.expander('Researched datasets that are not integrated (not counted above)'):
        candidates = reg.candidates()
        if candidates:
            st.dataframe([{k: c.get(k) for k in ('dataset_name', 'priority', 'decision', 'status', 'decision_reason') if k in c} for c in candidates], hide_index=True)
        else:
            st.write('None listed in the registry.')
