"""Display one monitoring record and its report downloads."""
from __future__ import annotations

import pandas as pd

from dashboard import config as C
from dashboard.components import charts, metric_cards as mc, report_generator, status_indicators as si, tables
from dashboard.services import model_service, registry_service as reg
from dashboard.services.prediction_service import history_row


def summary_table(st, records: list[dict]) -> None:
    frame = pd.DataFrame([history_row(r) for r in records])[['input', 'status', 'predicted_category', 'confidence', 'anomaly_result', 'anomaly_score', 'severity_index', 'input_validation']]
    tables.show(st, frame, 4, height=min(400, 38 * len(frame) + 40))


def validation(st, record: dict) -> None:
    status = record['input_validation']
    color = {'VALID': C.NORMAL, 'VALID WITH WARNINGS': C.WARNING, 'REJECTED': C.UNSUPPORTED_INPUT}.get(status, C.NOT_EVALUATED)
    st.markdown(f'**Input validation** {si.badge(status)}', unsafe_allow_html=True)
    if record['validation_checks']:
        tables.show(st, pd.DataFrame(record['validation_checks']))
    for warning in record['validation_warnings']:
        st.warning(warning)
    if record.get('preprocessing'):
        st.caption(f"Preprocessing applied: {record['preprocessing']}")
    _ = color


def outputs(st, record: dict, key: str, show_reports: bool = True) -> None:
    si.banner(st, 'Monitoring status', record['health_status'], record['status_reason'])
    if record['health_status'] == C.UNSUPPORTED_INPUT:
        validation(st, record)
        return
    category = reg.display_class(record['dataset_id'], record['task'], record['predicted_category']) if record['predicted_category'] is not None else 'n/a'
    anomaly = record.get('anomaly')
    severity = record.get('severity')
    mc.cards(st, [
        ('Predicted category', category, 'classifier output' if record['predicted_category'] is not None else 'anomaly task: no class'),
        ('Confidence', mc.fmt(record['confidence']) if record['confidence'] is not None else 'n/a', 'uncalibrated probability' if record['confidence'] is not None else 'score-based model'),
        ('Anomaly result', record['anomaly_status'], f"score {mc.fmt(anomaly['score'], 4)} / threshold {mc.fmt(anomaly['threshold'], 4)}" if anomaly else 'no validated detector'),
        ('Severity index', mc.fmt(severity['index']) if severity else C.NOT_AVAILABLE, 'experimental, dimensionless' if severity else 'not supported for this dataset'),
    ])
    uncertainty_cards(st, record)
    st.write('')
    left, right = st.columns([1.15, 1])
    with left:
        charts.show(st, charts.effect_bar(record['important_features'][:8], 'Important sensor features for this prediction'), key=f'{key}_eff')
        if record['explanation_method']:
            st.caption(record['explanation_method'] + ' Importance reflects model dependence, not physical causation.')
    with right:
        tables.key_values(st, {'Dataset': record['dataset_name'], 'Robot platform': record['robot_platform'], 'Task': record['task_title'], 'Model identifier': record['model_id'],
                               'Algorithm': record['algorithm'], 'Input': f"{record['input_method']} - {record['input_label']}", 'Prediction timestamp': record['timestamp'],
                               'Prediction ID': record['prediction_id'], 'Confidence note': record['confidence_note'] or '-'}, 'Prediction details')
    with st.expander('Input validation result', expanded=record['input_validation'] != 'VALID'):
        validation(st, record)
    with st.expander('Model information'):
        tables.key_values(st, model_service.model_details(record['dataset_id'], record['task']))
    with st.expander('Limitations'):
        for item in record['limitations']:
            st.markdown(f'- {item}')
        st.markdown(f"- {record['scope']}")
    if show_reports:
        downloads(st, record, key)


def uncertainty_cards(st, record: dict) -> None:
    """Phase 11 outputs: calibrated confidence, 90% conformal prediction set and anomaly-score percentile."""
    u = record.get('uncertainty') or {}
    pct = (record.get('anomaly') or {}).get('percentile')
    if not u and not pct:
        return
    cards = []
    if u:
        if u.get('calibrated_confidence') is not None:
            members = ', '.join(u.get('prediction_set_display') or []) or 'no class'
            cards.append(('Calibrated confidence', mc.fmt(u['calibrated_confidence']), f"temperature {u['temperature']:.2f}, fitted on validation data"))
            cards.append(('90% prediction set', u['status'], members))
        else:
            cards.append(('Calibrated confidence', C.NOT_EVALUATED, u.get('note', '')[:60]))
    if pct:
        cards.append(('Anomaly-score percentile', f"{pct['percentile']:.0f}", f"vs {pct['n_reference']} held-out normal recordings"))
    mc.cards(st, cards)
    if u.get('status') == 'AMBIGUOUS':
        st.warning('The 90% prediction set contains more than one class, so this prediction is uncertain. Treat the predicted category with caution.')
    notes = [u.get('note')] if u.get('note') else []
    if pct:
        notes.append('The percentile ranks the anomaly score against normal held-out recordings (for example 99 = higher than 99% of them). It is a rank, not a damage or health measure.')
    st.caption(' '.join(notes))


def downloads(st, record: dict, key: str) -> None:
    c1, c2, c3 = st.columns(3)
    stem = f"prediction_{record['dataset_id']}_{record['task']}_{record['prediction_id']}"
    c1.download_button('Download report (CSV)', report_generator.to_csv(record), file_name=f'{stem}.csv', mime='text/csv', key=f'{key}_csv')
    if report_generator.pdf_available():
        try:
            c2.download_button('Download report (PDF)', report_generator.to_pdf(record), file_name=f'{stem}.pdf', mime='application/pdf', key=f'{key}_pdf')
        except Exception as exc:  # noqa: BLE001
            c2.warning(f'PDF report could not be generated: {exc}')
    else:
        c2.info('PDF export needs the reportlab package (pip install reportlab).')
    c3.download_button('Download report (TXT)', report_generator.to_text(record).encode('utf-8'), file_name=f'{stem}.txt', mime='text/plain', key=f'{key}_txt')
