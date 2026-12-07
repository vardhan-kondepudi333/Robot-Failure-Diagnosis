"""Page 11 - Sensor signal visualisation of recorded data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.components import charts, metric_cards as mc, status_indicators as si, tables
from dashboard.services import data_service, registry_service as reg

NORMAL_WORDS = ('normal', 'success', 'ok', 'healthy', 'free_motion', 'no event')


def _is_normal(label: str) -> bool:
    text = str(label).lower()
    return any(w in text for w in NORMAL_WORDS) and 'no grasp' not in text and 'no approach' not in text and 'no release' not in text


def render() -> None:
    mc.header(st, 'Sensor Visualisation', 'Inspect recorded sensor channels. Only channels that exist in the selected dataset are offered.')
    mc.scope(st, 'Recordings come from training or validation partitions only. Sampling rates and units are shown only where the source documents them.')
    datasets = reg.datasets()
    dataset_id = st.selectbox('Dataset', [d.dataset_id for d in datasets], format_func=lambda i: reg.dataset(i).name, key='sv2_ds')
    samples = data_service.signal_samples(dataset_id)
    if not samples:
        si.not_available(st, 'Cached recordings', 'No cached recordings. Run: python -m dashboard.build_demo_cache')
        return
    labels = {str(s['sample_id']): f"{s['sample_id']} · {s['label']} · {s['partition']}" for s in samples}
    ids = list(labels)
    sample_id = st.selectbox('Recording', ids, format_func=labels.get, key=f'sv2_rec_{dataset_id}')
    frame, time_col, channels, meta = data_service.signal_frame(dataset_id, sample_id)
    if frame.empty:
        st.error('The selected recording has no rows.')
        return
    st.caption(f"Time axis: {meta.get('time_unit')}. Units: {meta.get('units')}" + (f" Note: {meta['note']}" if meta.get('note') else ''))
    default = channels[:3] if len(channels) > 6 else channels
    chosen = st.multiselect('Channels', channels, default=default, key=f'sv2_ch_{dataset_id}')
    if not chosen:
        st.info('Select at least one channel.')
        return
    t = frame[time_col].to_numpy(dtype=float)
    lo, hi = float(np.nanmin(t)), float(np.nanmax(t))
    window = st.slider('Time window', min_value=lo, max_value=hi, value=(lo, hi), key=f'sv2_win_{dataset_id}_{sample_id}') if hi > lo else (lo, hi)
    part = frame[(frame[time_col] >= window[0]) & (frame[time_col] <= window[1])]
    charts.show(st, charts.time_series(part, time_col, chosen, f'Recording {sample_id}', meta.get('time_unit', time_col)), key='sv2_ts')
    st.markdown('**Signal statistics (selected window)**')
    stats = part[chosen].agg(['count', 'mean', 'std', 'min', 'max']).T
    stats['rms'] = np.sqrt((part[chosen] ** 2).mean())
    stats['range'] = stats['max'] - stats['min']
    tables.show(st, stats.reset_index().rename(columns={'index': 'channel'}), 4)

    st.subheader('Normal versus abnormal comparison')
    normal = [s for s in samples if _is_normal(s['label'])]
    abnormal = [s for s in samples if not _is_normal(s['label'])]
    if not normal or not abnormal:
        reason = ('ME-AD faulty cycles belong to every official test split, so none are cached.' if dataset_id == 'additional_dataset_05' else
                  'The cache holds no recording of one of the two kinds for this dataset.')
        si.not_available(st, 'Normal vs abnormal comparison', reason)
        return
    c1, c2, c3 = st.columns(3)
    a_id = c1.selectbox('Normal recording', [str(s['sample_id']) for s in normal], format_func=labels.get, key=f'sv2_n_{dataset_id}')
    b_id = c2.selectbox('Abnormal recording', [str(s['sample_id']) for s in abnormal], format_func=labels.get, key=f'sv2_a_{dataset_id}')
    channel = c3.selectbox('Channel', channels, key=f'sv2_cc_{dataset_id}')
    a, *_ = data_service.signal_frame(dataset_id, a_id)
    b, *_ = data_service.signal_frame(dataset_id, b_id)
    if dataset_id in (reg.HANDOVER, 'additional_dataset_01'):
        a = a.assign(**{time_col: a[time_col] - a[time_col].iloc[0]})
        b = b.assign(**{time_col: b[time_col] - b[time_col].iloc[0]})
    charts.show(st, charts.compare_series(a, b, time_col, channel, f'{a_id} (normal)', f'{b_id} (abnormal)', meta.get('time_unit', time_col)), key='sv2_cmp')
    comp = pd.DataFrame({'statistic': ['mean', 'std', 'min', 'max', 'rms'],
                         f'{a_id} (normal)': [a[channel].mean(), a[channel].std(), a[channel].min(), a[channel].max(), float(np.sqrt((a[channel] ** 2).mean()))],
                         f'{b_id} (abnormal)': [b[channel].mean(), b[channel].std(), b[channel].min(), b[channel].max(), float(np.sqrt((b[channel] ** 2).mean()))]})
    tables.show(st, comp, 4)
    st.caption('A difference between two recordings is an observation about these recordings only, not a general rule.')
