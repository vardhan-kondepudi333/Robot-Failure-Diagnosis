"""Page 10 - Dataset explorer (structure and quality; no per-row test labels)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components import charts, metric_cards as mc, tables
from dashboard.services import data_service, registry_service as reg

UNITS = {reg.UCI: 'Uncalibrated force and torque counts (UCI documentation).', reg.HANDOVER: 'Wrench units are not stated in the datasheet (treated as wrench units, WU).'}


def render() -> None:
    mc.header(st, 'Dataset Explorer', 'Structure, class balance and data quality of each integrated dataset.')
    mc.scope(st, 'Class counts are shown for training and validation partitions. Test partitions are shown as totals only, so the page cannot be used to tune models on test labels.')
    datasets = reg.datasets()
    dataset_id = st.selectbox('Dataset', [d.dataset_id for d in datasets], format_func=lambda i: reg.dataset(i).name, key='de_ds')
    d = reg.dataset(dataset_id)
    try:
        from additional_datasets.dataset_profiles import PROFILES
        profile = PROFILES.get(dataset_id, {})
    except Exception:  # noqa: BLE001
        profile = {}
    with st.spinner('Reading processed data...'):
        try:
            summary = data_service.explorer_summary(dataset_id)
        except Exception as exc:  # noqa: BLE001
            st.error(f'Processed data could not be read: {exc}')
            return
    audit = data_service.audit(dataset_id) if dataset_id not in (reg.UCI, reg.HANDOVER) else {}
    mc.cards(st, [('Usable observations', d.usable_observations, 'registry'), ('Robot platform', d.robot_platform, ''), ('Model features', len(summary['feature_names']), 'numeric features'),
                  ('Data quality', d.integrity_status or 'VALIDATED (Phase 1/5 audits)', 'integrity status')])
    st.write('')
    left, right = st.columns(2)
    with left:
        tables.key_values(st, {'Sensor channels': ', '.join(d.sensor_modalities), 'Sensor format': d.sensor_format, 'Original units': profile.get('units', UNITS.get(dataset_id, '-')),
                               'Sampling rate': profile.get('sampling_rate', 'Not documented' if dataset_id == reg.UCI else '-'), 'Calibration': profile.get('calibration', '-'),
                               'Dataset structure': summary.get('structure'), 'Trial identifiers': profile.get('trial_ids', '-'), 'Official split': profile.get('official_split', '-')}, 'Structure and units')
    with right:
        quality = {'Missing values in processed features': summary.get('missing_values', '0 (Phase 1 audit)'), **{k.replace('_', ' '): v for k, v in audit.items() if not isinstance(v, (dict, list))}}
        if dataset_id == reg.UCI:
            quality.update({'Duplicates': 'LP2 and LP3 hold identical sensor data; LP4 records reappear in LP5 (Phase 1 audit). Grouping prevents leakage.',
                            'Conflicting labels': 'LP5 rows 44 and 45 share identical sensors with different labels (quarantined).'})
        if dataset_id == reg.HANDOVER:
            quality.update({'Flat recordings excluded': '14 (10 training, 1 validation, 3 test)', 'Trial IDs': 'Local to each partition; keys use <split>/<trial_id>.'})
        tables.key_values(st, quality, 'Data quality')
    st.subheader('Available failure categories')
    st.write(', '.join(d.failure_categories) or '-')
    st.subheader('Class distribution')
    dist = summary['class_distribution']
    group = 'task' if 'task' in dist else 'partition'
    color = 'partition' if 'partition' in dist and group != 'partition' else ('robot' if 'robot' in dist else None)
    fig = px.bar(dist, x='class', y='records', color=color, facet_col=group if group in dist and dist[group].nunique() <= 8 else None, barmode='group', title='Records per class')
    fig.update_layout(height=420)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split('=')[-1]))
    charts.show(st, fig, key='de_dist')
    st.caption(summary.get('note', ''))
    with st.expander('Class distribution table'):
        tables.show(st, dist)
    with st.expander(f"Feature names ({len(summary['feature_names'])})"):
        st.dataframe(pd.DataFrame({'feature': summary['feature_names']}), hide_index=True, height=300)
    if profile.get('dictionary'):
        with st.expander('Source data dictionary'):
            st.dataframe(pd.DataFrame(profile['dictionary'], columns=['column', 'meaning', 'use']), hide_index=True)
    with st.expander('Source, citation and limitations'):
        st.markdown(f'- **Source:** {d.source}\n- **Citation:** {d.citation}\n- **License:** {d.license}')
        for item in d.limitations:
            st.markdown(f'- {item}')
