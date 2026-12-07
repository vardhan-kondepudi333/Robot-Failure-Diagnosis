"""Individual prediction reports as CSV, plain text and PDF.

The report contains only what the record contains. It adds no claims beyond the record's own
interpretation sentence and the dataset limitations from the registry.
"""
from __future__ import annotations

import io

import pandas as pd

from dashboard import config as C
from dashboard.services import registry_service as reg


def interpretation(record: dict) -> str:
    status = record['health_status']
    if status == C.UNSUPPORTED_INPUT:
        return f"The input was rejected, so no model was run. Reason: {record['status_reason']}"
    if status == C.MODEL_UNAVAILABLE:
        return f"No prediction was produced because the registered model is unavailable. Reason: {record['status_reason']}"
    parts = []
    if record['predicted_category'] is not None:
        conf = f" with an uncalibrated confidence of {record['confidence']:.3f}" if record['confidence'] is not None else ''
        parts.append(f"The {record['algorithm'] or 'registered'} model assigned this recorded {('window' if record['dataset_id'] == reg.UCI else 'input')} to "
                     f"'{reg.display_class(record['dataset_id'], record['task'], record['predicted_category'])}'{conf}.")
    if record.get('anomaly'):
        a = record['anomaly']
        parts.append(f"The {a['detector']} anomaly score was {a['score']:.4f} against a threshold of {a['threshold']:.4f}, so the input is labelled {record['anomaly_status']}.")
    if record.get('severity'):
        s = record['severity']
        parts.append(f"The experimental abnormality severity index was {s['index']:.3f} ({s['description'].lower()}; {s['reference_percentile']:.0f}th percentile of the task's normal reference records). "
                     'It is a dimensionless index, not a measure of physical damage.')
    parts.append(f"Overall status: {status}. {record['status_reason']}")
    parts.append('This result describes a recorded execution and does not predict future failures.')
    return ' '.join(parts)


def sections(record: dict) -> list[tuple[str, str]]:
    """The 13 report items required by the Phase 8B brief, in order, plus item 14 (Phase 11 uncertainty)."""
    anomaly, severity = record.get('anomaly'), record.get('severity')
    features = '; '.join(f"{f['name']} ({f['effect']:+.3f})" for f in record['important_features'][:5]) or 'Not available for this result.'
    checks = '; '.join(f"{c['check']}: {c['result']}" for c in record['validation_checks']) or '-'
    return [
        ('1. Project', C.PROJECT_NAME),
        ('2. Dataset', f"{record['dataset_name']} ({record['dataset_id']})"),
        ('3. Robot platform', str(record['robot_platform'])),
        ('4. Task', f"{record['task']} - {record['task_title']}"),
        ('5. Input validation', f"{record['input_validation']} ({record['input_method']}: {record['input_label']}). Checks: {checks}"
                                + (f". Warnings: {'; '.join(record['validation_warnings'])}" if record['validation_warnings'] else '')),
        ('6. Predicted failure category', reg.display_class(record['dataset_id'], record['task'], record['predicted_category']) if record['predicted_category'] is not None else 'Not applicable (anomaly task) or not produced.'),
        ('7. Prediction confidence', f"{record['confidence']:.4f} - {record['confidence_note']}" if record['confidence'] is not None else (record['confidence_note'] or 'Not available.')),
        ('8. Anomaly result', f"{record['anomaly_status']}: score {anomaly['score']:.4f}, threshold {anomaly['threshold']:.4f} ({anomaly['detector']}; validation false-positive rate "
                              f"{anomaly['validation_fpr']:.3f})" if anomaly and anomaly.get('validation_fpr') is not None else (f"{record['anomaly_status']}: score {anomaly['score']:.4f}, threshold {anomaly['threshold']:.4f}" if anomaly else record['anomaly_status'])),
        ('9. Severity index', f"{severity['index']:.4f} (EXPERIMENTAL; {severity['description']}; {severity['reference_percentile']:.0f}th percentile of normal reference)" if severity else C.NOT_AVAILABLE),
        ('10. Important sensor features', features + (f" Method: {record['explanation_method']}" if record['explanation_method'] else '')),
        ('11. Model information', f"{record['model_id']} | algorithm {record['algorithm']} | preprocessing {record['preprocessing']}"),
        ('12. Interpretation', interpretation(record)),
        ('13. Limitations', ' '.join(record['limitations'] + [record['scope'], 'Feature importance shows model dependence, not physical causation.'])),
        ('14. Uncertainty (Phase 11)', uncertainty_text(record)),
    ]


def uncertainty_text(record: dict) -> str:
    u, pct = record.get('uncertainty') or {}, (record.get('anomaly') or {}).get('percentile')
    parts = []
    if u.get('calibrated_confidence') is not None:
        parts.append(f"Calibrated confidence {u['calibrated_confidence']:.4f}; 90% prediction set: {', '.join(u.get('prediction_set_display') or []) or 'no class'} ({u['status']}). {u.get('note', '')}")
    elif u:
        parts.append(f"Calibrated confidence: {u.get('status')} ({u.get('note', '')})")
    if pct:
        parts.append(f"Anomaly-score percentile {pct['percentile']:.1f} against {pct['n_reference']} held-out normal recordings ({pct['reference']}); a rank, not a damage measure.")
    return ' '.join(parts) or 'Not available for this result.'


def to_csv(record: dict) -> bytes:
    frame = pd.DataFrame(sections(record), columns=['item', 'value'])
    meta = pd.DataFrame([('Prediction ID', record['prediction_id']), ('Timestamp', record['timestamp']), ('Status', record['health_status'])], columns=['item', 'value'])
    return pd.concat([meta, frame]).to_csv(index=False).encode('utf-8')


def to_text(record: dict) -> str:
    lines = [C.APP_NAME, f"Prediction report {record['prediction_id']} - {record['timestamp']}", '']
    for title, value in sections(record):
        lines += [title, f'   {value}', '']
    return '\n'.join(lines)


def pdf_available() -> bool:
    try:
        import reportlab  # noqa: F401
        return True
    except ImportError:
        return False


def to_pdf(record: dict) -> bytes:
    """Render the report with reportlab. Raises ImportError when reportlab is not installed."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from xml.sax.saxutils import escape

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                            title=f"Prediction report {record['prediction_id']}", author=C.APP_NAME)
    styles = getSampleStyleSheet()
    body = ParagraphStyle('body', parent=styles['BodyText'], fontSize=9.5, leading=12.5)
    key = ParagraphStyle('key', parent=body, fontName='Helvetica-Bold')
    story = [Paragraph(escape(C.APP_NAME), styles['Title']), Paragraph(escape(C.APP_SUBTITLE), body), Spacer(1, 4 * mm),
             Paragraph(escape(f"Prediction report {record['prediction_id']} | {record['timestamp']} | Status: {record['health_status']}"), key), Spacer(1, 3 * mm)]
    rows = [[Paragraph(escape(t), key), Paragraph(escape(str(v)), body)] for t, v in sections(record)]
    table = Table(rows, colWidths=[45 * mm, 129 * mm])
    table.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'TOP'), ('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#B0B7C3')),
                               ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#EEF1F5')), ('LEFTPADDING', (0, 0), (-1, -1), 5), ('RIGHTPADDING', (0, 0), (-1, -1), 5)]))
    story += [table, Spacer(1, 4 * mm), Paragraph(escape(C.SCOPE_STATEMENT), body)]
    doc.build(story)
    return buffer.getvalue()
