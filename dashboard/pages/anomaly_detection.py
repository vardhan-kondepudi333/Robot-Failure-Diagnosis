"""Page 5 - Anomaly detection with the validated detectors."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import config as C
from dashboard.components import charts, input_panel, metric_cards as mc, result_view, status_indicators as si, tables
from dashboard.services import history_service, model_service, prediction_service, registry_service as reg, results_service

LIMITS = {
    reg.UCI: 'Few normal records (20-44 per task); normal records sit in few contiguous file blocks, so ROC-AUC may be optimistic.',
    'additional_dataset_01': 'Poor separation on the test period (ROC-AUC 0.583); most grip-loss and protective-stop rows are missed.',
    'additional_dataset_02': 'Normal behaviour shifts between the training setting and later recordings, so 34% of normal test samples are flagged.',
    'additional_dataset_04': 'Very low recall (0.049): almost all screwdriving faults score as normal.',
    'additional_dataset_05': 'Healthy cycles come first and faulty cycles last, so drift and fault are confounded; task 3 recall is 0.020; detectors fail on unseen operations (tasks 2, 4, 5, 6 are not served).',
}


def detector_catalogue() -> list[tuple[reg.DatasetInfo, reg.TaskInfo, str]]:
    out = []
    for d in reg.datasets():
        if d.dataset_id == reg.UCI:
            out += [(d, reg.task(d.dataset_id, t), f'{t} - Phase 5 Isolation Forest') for t in reg.UCI_VALIDATED_ANOMALY_TASKS]
        out += [(d, t, f'{t.task} - {t.algorithm}') for t in d.tasks if t.task_type == 'anomaly_detection']
    return out


def render() -> None:
    mc.header(st, 'Anomaly Detection', 'Unsupervised detectors trained on normal recordings only. Thresholds were fixed on normal validation data before testing.')
    mc.scope(st)
    catalogue = detector_catalogue()
    rows = []
    for d, t, label in catalogue:
        v = results_service.detector_validation(d.dataset_id, t.task)
        try:
            threshold = model_service.detector_threshold(d.dataset_id, t.task)
        except Exception:  # noqa: BLE001
            threshold = None
        rows.append({'dataset': d.name, 'task': t.task, 'detector': v.get('detector', t.algorithm), 'threshold': threshold, 'threshold policy': v.get('threshold_policy'),
                     'false-positive rate': v.get('false_positive_rate'), 'recall': v.get('recall'), 'ROC-AUC': v.get('roc_auc'), 'evaluation': v.get('evaluation')})
    st.subheader('Validated detectors')
    tables.show(st, pd.DataFrame(rows), 4)
    st.caption('Datasets without a row have no validated detector: KUKA LWR4+ (no normal-only training design) and Handover (no detector trained). '
               'UCI LP3 shares its records with LP2 and was not separately validated. Rates are from the saved evaluations, not recomputed.')

    st.subheader('Score a recorded input')
    names = [f'{d.name} · {label}' for d, t, label in catalogue]
    choice = st.selectbox('Detector', range(len(catalogue)), format_func=names.__getitem__, key='ad_choice')
    dataset, task, _ = catalogue[choice]
    platform = dataset.platforms[0]
    v = results_service.detector_validation(dataset.dataset_id, task.task)
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(mc.card('Detector', v.get('detector', task.algorithm)), unsafe_allow_html=True)
    c2.markdown(mc.card('Decision threshold', mc.fmt(model_service.detector_threshold(dataset.dataset_id, task.task), 4), 'q95 of normal scores'), unsafe_allow_html=True)
    c3.markdown(mc.card('Validation FPR', mc.fmt(v.get('false_positive_rate')), v.get('evaluation', '')), unsafe_allow_html=True)
    c4.markdown(mc.card('Recall', mc.fmt(v.get('recall')), 'share of anomalies flagged'), unsafe_allow_html=True)
    st.warning('Detection limitation: ' + LIMITS.get(dataset.dataset_id, 'See the dataset limitations.'))
    prepared, rejected = input_panel.render(st, dataset, task, platform, 'ad')
    key = 'ad_last'
    if rejected is not None:
        st.session_state[key] = [rejected]
    elif prepared is not None and st.button(f'Run anomaly detector ({len(prepared.observations)} observation{"s" if len(prepared.observations) > 1 else ""})', type='primary', key='ad_run'):
        records = prediction_service.run(prepared)
        history_service.add(st.session_state, records)
        st.session_state[key] = records
    records = [r for r in st.session_state.get(key, []) if r['dataset_id'] == dataset.dataset_id and r['task'] == task.task]
    if not records:
        return
    st.divider()
    if len(records) > 1:
        result_view.summary_table(st, records)
        index = st.selectbox('Show details for', range(len(records)), format_func=lambda i: records[i]['input_label'], key='ad_detail')
    else:
        index = 0
    record = records[index]
    if record.get('anomaly'):
        left, right = st.columns([1, 1.3])
        with left:
            charts.show(st, charts.gauge(record['anomaly']['score'], record['anomaly']['threshold'], f"{record['anomaly']['detector']} score"), key=f"ad_g_{record['prediction_id']}")
            st.caption(record['anomaly']['score_meaning'] + ' Scores are relative to this dataset only and are not comparable across datasets.')
        with right:
            si.banner(st, 'Anomaly decision', record['anomaly_status'], record['status_reason'])
            charts.show(st, charts.effect_bar(record['important_features'][:6], 'Signals that most change the anomaly score'), key=f"ad_e_{record['prediction_id']}")
    result_view.outputs(st, record, key=f"ad_{record['prediction_id']}")
