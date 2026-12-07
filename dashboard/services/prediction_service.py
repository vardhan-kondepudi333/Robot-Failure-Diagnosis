"""Run validated inputs through the existing prediction interface and build monitoring records.

Each record holds only outputs the served model or a validated calculation actually supports.
Missing capabilities are labelled NOT EVALUATED, MODEL UNAVAILABLE or NOT AVAILABLE. No overall
health percentage is produced, because no such score has been validated.
"""
from __future__ import annotations

import re
import uuid

import numpy as np
from datetime import datetime

from dashboard import config as C
from dashboard.services import model_service, registry_service as reg, results_service, uncertainty_service
from dashboard.services.validation_service import REJECTED, PreparedInput

HANDOVER_TASK_CODES = {'robot to human handover': 'R2H', 'human to robot handover': 'H2R'}
SEVERITY_FORMULA = ('ASI = 0.4 x (max_t |F(t)| / 60)\n    + 0.3 x (sum_t |F(t)|^2 / 50000)\n    + 0.3 x (max_t |T(t)| / 15)\n'
                    'where |F| and |T| are the resultant force and torque at each of the 15 time steps (uncalibrated counts).')


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec='seconds')


def _features_from(result_features, dataset_id: str) -> list[dict]:
    out = []
    for item in result_features or []:
        if isinstance(item, dict) and 'signal' in item:
            out.append({'name': item['signal'], 'effect': float(item['effect']), 'detail': 'signal group'})
        elif isinstance(item, dict) and 'feature' in item:
            out.append({'name': item['feature'], 'effect': float(item.get('effect_on_predicted_class_score', 0.0)),
                        'detail': f"value {item.get('value')}, normal median {item.get('normal_median')}, channels {', '.join(item.get('sensor_channels', []))}"})
        elif isinstance(item, str):
            match = re.match(r'(.+) \(effect ([-+0-9.eE]+)\)', item)
            out.append({'name': match.group(1) if match else item, 'effect': float(match.group(2)) if match else 0.0, 'detail': 'signal group'})
    return out


EXPLANATION_NOTE = {
    'registry_model': 'Occlusion: change in the predicted-class probability (or anomaly score) when all features of one signal are replaced by their training medians.',
    reg.UCI: 'Occlusion: change in the predicted-class probability when one feature is replaced by the normal-training median (Phase 5 engine).',
    reg.HANDOVER: 'Signal occlusion from the frozen Phase 7 model (explain_signals): change in predicted-class probability.',
}


def _base_record(prepared: PreparedInput, info: reg.TaskInfo, dataset: reg.DatasetInfo, label: str) -> dict:
    return {
        'prediction_id': uuid.uuid4().hex[:10], 'timestamp': _now(), 'dataset_id': dataset.dataset_id, 'dataset_name': dataset.name,
        'robot_platform': prepared.platform or dataset.robot_platform, 'task': info.task, 'task_title': info.title, 'task_type': info.task_type, 'group': info.group,
        'model_id': info.model_id, 'algorithm': info.algorithm, 'input_method': prepared.report.input_method, 'input_label': label,
        'input_validation': prepared.report.status, 'validation_checks': prepared.report.checks, 'validation_warnings': list(prepared.report.warnings),
        'preprocessing': prepared.report.preprocessing or dataset.preprocessing_module,
        'predicted_category': None, 'confidence': None, 'confidence_note': None,
        'anomaly': None, 'anomaly_status': C.NOT_EVALUATED, 'severity': None, 'severity_status': C.NOT_AVAILABLE,
        'important_features': [], 'explanation_method': None, 'health_status': C.NOT_EVALUATED, 'status_reason': '', 'message': None, 'uncertainty': None,
        'limitations': list(dataset.limitations), 'scope': C.SCOPE_STATEMENT,
    }


def rejected_record(dataset_id: str, task: str, platform: str | None, input_method: str, report=None, message: str = '') -> dict:
    """A record for input that failed validation. No model is run."""
    try:
        dataset = reg.dataset(dataset_id)
        info = reg.task(dataset_id, task)
        name, title, task_type, group, model_id = dataset.name, info.title, info.task_type, info.group, info.model_id
        limitations = dataset.limitations
    except KeyError:
        name, title, task_type, group, model_id, limitations = dataset_id, task, None, None, None, []
    return {'prediction_id': uuid.uuid4().hex[:10], 'timestamp': _now(), 'dataset_id': dataset_id, 'dataset_name': name, 'robot_platform': platform, 'task': task,
            'task_title': title, 'task_type': task_type, 'group': group, 'model_id': model_id, 'algorithm': None, 'input_method': input_method, 'input_label': '-',
            'input_validation': REJECTED, 'validation_checks': report.checks if report else [], 'validation_warnings': [], 'preprocessing': '',
            'predicted_category': None, 'confidence': None, 'confidence_note': None, 'anomaly': None, 'anomaly_status': C.NOT_EVALUATED,
            'severity': None, 'severity_status': C.NOT_AVAILABLE, 'important_features': [], 'explanation_method': None, 'uncertainty': None,
            'health_status': C.UNSUPPORTED_INPUT, 'status_reason': message or (report.summary() if report else 'Input rejected.'), 'message': message,
            'limitations': limitations, 'scope': C.SCOPE_STATEMENT}


def run(prepared: PreparedInput) -> list[dict]:
    """Score every observation of a validated input with exactly one registered model."""
    dataset, info = reg.dataset(prepared.dataset_id), reg.task(prepared.dataset_id, prepared.task)
    status = model_service.model_status(prepared.dataset_id, prepared.task)
    records = []
    for observation, label in zip(prepared.observations, prepared.row_labels):
        record = _base_record(prepared, info, dataset, label)
        if status['status'] != model_service.AVAILABLE:
            record.update(health_status=C.MODEL_UNAVAILABLE, status_reason=status['message'], anomaly_status=C.MODEL_UNAVAILABLE, message=status['message'])
            records.append(record)
            continue
        try:
            if prepared.dataset_id == reg.UCI:
                _run_uci(record, prepared, observation)
            elif prepared.dataset_id == reg.HANDOVER:
                _run_handover(record, prepared, observation)
            else:
                _run_registry(record, prepared, observation, info)
        except Exception as exc:  # noqa: BLE001 - a failed prediction is reported, never replaced
            record.update(health_status=C.MODEL_UNAVAILABLE, status_reason=f'Prediction failed: {exc}', message=f'Prediction failed: {exc}')
        records.append(record)
    return records


def _apply_common(record: dict, result: dict) -> bool:
    record['model_id'] = result.get('model_id') or record['model_id']
    record['message'] = result.get('message')
    if result.get('prediction_status') == 'COMPLETED':
        return True
    if result.get('prediction_status') == 'BLOCKED':
        record.update(health_status=C.MODEL_UNAVAILABLE, status_reason=result.get('message') or 'Model blocked.')
    else:
        record.update(health_status=C.UNSUPPORTED_INPUT, input_validation=REJECTED, status_reason=result.get('message') or 'Rejected by the prediction interface.')
    return False


def _classification_status(record: dict, normal_class: str | None) -> None:
    if normal_class is None:
        return
    if str(record['predicted_category']) == normal_class:
        record.update(health_status=C.NORMAL, status_reason=f'The classifier predicted the normal class ({reg.display_class(record["dataset_id"], record["task"], normal_class)}).')
    else:
        record.update(health_status=C.ABNORMAL, status_reason=f'The classifier predicted a non-normal class ({reg.display_class(record["dataset_id"], record["task"], record["predicted_category"])}).')


def _run_registry(record: dict, prepared: PreparedInput, observation: dict, info: reg.TaskInfo) -> None:
    api = model_service.interface()
    result = api.predict(prepared.dataset_id, prepared.task, observation, robot_platform=prepared.platform, model_id=info.model_id)
    record['important_features'] = _features_from(result.get('important_features'), prepared.dataset_id)
    record['explanation_method'] = EXPLANATION_NOTE['registry_model']
    if not _apply_common(record, result):
        return
    if info.task_type == 'anomaly_detection':
        anomaly = result['anomaly_result']
        validation = results_service.detector_validation(prepared.dataset_id, prepared.task)
        record['anomaly'] = {'detector': info.algorithm, 'score': anomaly['anomaly_score'], 'threshold': anomaly['threshold'], 'is_anomaly': bool(anomaly['is_anomaly']),
                             'validation_fpr': validation.get('false_positive_rate'), 'validation_recall': validation.get('recall'), 'score_meaning': 'Negative Isolation Forest score; higher is more anomalous.'}
        record['anomaly_status'] = C.ABNORMAL if anomaly['is_anomaly'] else C.NORMAL
        record['anomaly']['percentile'] = _percentile(prepared.dataset_id, prepared.task, anomaly['anomaly_score'])
        record['health_status'] = record['anomaly_status']
        record['status_reason'] = f"Anomaly score {anomaly['anomaly_score']:.4f} {'exceeds' if anomaly['is_anomaly'] else 'does not exceed'} the threshold {anomaly['threshold']:.4f}."
        record['confidence_note'] = 'Anomaly detectors give a score, not a class probability.'
    else:
        record['predicted_category'] = result['predicted_class']
        record['confidence'] = result['prediction_confidence']
        record['confidence_note'] = result.get('message')
        _classification_status(record, reg.NORMAL_CLASS.get((prepared.dataset_id, prepared.task)))
        record['anomaly_status'] = C.NOT_EVALUATED
        record['uncertainty'] = _uncertainty(record, prepared.dataset_id, prepared.task, observation, prepared.platform)
    if record['input_validation'] != REJECTED and prepared.report.warnings and record['health_status'] == C.NORMAL:
        record['status_reason'] += ' Input had validation warnings; review them.'


def _run_uci(record: dict, prepared: PreparedInput, matrix) -> None:
    api = model_service.interface()
    result = api.predict(reg.UCI, prepared.task, matrix)
    if not _apply_common(record, result):
        return
    report = api.unified.uci_engine.assess(prepared.task, matrix)  # same frozen Phase 5 engine, for threshold and severity details
    bundle = api.unified.uci_engine.load_bundle(prepared.task)
    record['algorithm'] = bundle['candidate'].get('algorithm') if isinstance(bundle.get('candidate'), dict) else str(bundle['model_id']).split('-')[1]
    record['predicted_category'] = result['predicted_class']
    record['confidence'] = result['prediction_confidence']
    record['confidence_note'] = f'{report.confidence_type}. Nested-CV recall for this class: {report.validated_class_recall:.3f}.'
    record['important_features'] = _features_from(result.get('important_features'), reg.UCI)
    record['explanation_method'] = EXPLANATION_NOTE[reg.UCI]
    record['validation_warnings'] += list(report.warnings)
    if report.warnings:
        record['input_validation'] = 'VALID WITH WARNINGS'
    if prepared.task in reg.UCI_VALIDATED_ANOMALY_TASKS:
        validation = results_service.detector_validation(reg.UCI, prepared.task)
        record['anomaly'] = {'detector': 'Isolation_Forest (Phase 5, combined_122 features)', 'score': report.anomaly_score, 'threshold': report.anomaly_threshold,
                             'is_anomaly': report.anomaly_status == 'ANOMALOUS', 'validation_fpr': validation.get('false_positive_rate'), 'validation_recall': validation.get('recall'),
                             'score_meaning': 'Negative Isolation Forest score; higher is more anomalous.'}
        record['anomaly_status'] = C.ABNORMAL if record['anomaly']['is_anomaly'] else C.NORMAL
        record['anomaly']['percentile'] = _percentile(reg.UCI, prepared.task, report.anomaly_score)
        mapping = {'NORMAL': C.NORMAL, 'ABNORMAL': C.ABNORMAL, 'REVIEW REQUIRED': C.WARNING}
        record['health_status'] = mapping.get(report.execution_status, C.WARNING)
        record['status_reason'] = report.recommendation if report.execution_status != 'NORMAL' else 'Classifier and validated anomaly detector agree that the window is normal.'
    else:
        record['anomaly_status'] = C.NOT_EVALUATED
        record['status_reason'] = 'Anomaly detection was not validated for LP3 (it shares its records with LP2); status comes from the classifier only.'
        _classification_status(record, reg.NORMAL_CLASS[(reg.UCI, prepared.task)])
    record['severity'] = {'index': report.abnormality_severity_index, 'reference_percentile': report.severity_reference_percentile, 'description': report.severity_description,
                          'components': _severity_components(matrix), 'formula': SEVERITY_FORMULA}
    record['severity_status'] = 'EXPERIMENTAL'


def _severity_components(matrix) -> dict:
    from severity_estimation.severity_index import ExperimentalAbnormalitySeverityIndex
    row = ExperimentalAbnormalitySeverityIndex().components(matrix).iloc[0]
    return {k: float(v) for k, v in row.items()}


def _run_handover(record: dict, prepared: PreparedInput, observation: dict) -> None:
    api = model_service.interface()
    task_code = observation.get('handover_task')
    result = api.predict(reg.HANDOVER, 'outcome_classification', observation, robot_platform=prepared.platform)
    record['important_features'] = _features_from(result.get('important_features'), reg.HANDOVER)
    record['explanation_method'] = EXPLANATION_NOTE[reg.HANDOVER]
    record['task_title'] = f"{record['task_title']} - {task_code}"
    if not _apply_common(record, result):
        return
    record['predicted_category'] = result['predicted_class']
    record['confidence'] = result['prediction_confidence']
    record['confidence_note'] = 'Uncalibrated classifier probability.'
    _classification_status(record, 'success')
    record['anomaly_status'] = C.NOT_EVALUATED
    record['uncertainty'] = _uncertainty(record, reg.HANDOVER, 'outcome_classification', observation, prepared.platform)


def _percentile(dataset_id: str, task: str, score) -> dict | None:
    try:
        return uncertainty_service.anomaly_percentile(dataset_id, task, score)
    except Exception:  # noqa: BLE001 - optional Phase 11 output; absence is shown as not available
        return None


def _uncertainty(record: dict, dataset_id: str, task: str, observation, platform) -> dict:
    """Phase 11 calibrated confidence and conformal set. The served prediction itself is unchanged."""
    try:
        out = uncertainty_service.probabilities(dataset_id, task, observation, platform)
        if out is None:
            return {'status': C.NOT_EVALUATED, 'note': 'No held-out calibration data exist for this model.'}
        classes, probs = out
        top = classes[int(np.argmax(probs))]
        served = record['predicted_category']
        if dataset_id == reg.HANDOVER:
            from health_monitoring.unified_interface import HANDOVER_TASKS, OUTCOME_NAMES
            names = OUTCOME_NAMES[HANDOVER_TASKS[observation['handover_task']]]
            classes = [names[int(c)] for c in classes]
            top = classes[int(np.argmax(probs))]
        if str(top) != str(served):
            return {'status': C.NOT_EVALUATED, 'note': 'Consistency check failed: recomputed probabilities disagree with the served prediction.'}
        result = uncertainty_service.assess(dataset_id, task, classes, np.asarray(probs, dtype=float))
        if result.get('prediction_set') is not None:
            result['prediction_set_display'] = [reg.display_class(dataset_id, task, c) if dataset_id != reg.HANDOVER else str(c) for c in result['prediction_set']]
        return result
    except Exception as exc:  # noqa: BLE001
        return {'status': C.NOT_EVALUATED, 'note': f'Uncertainty could not be computed: {exc}'}


def with_handover_task(observation: dict, task_code: str) -> dict:
    return {**observation, 'handover_task': task_code}


def history_row(record: dict) -> dict:
    """Flat row for the session history table and CSV export."""
    anomaly = record.get('anomaly') or {}
    severity = record.get('severity') or {}
    return {'timestamp': record['timestamp'], 'prediction_id': record['prediction_id'], 'dataset': record['dataset_name'], 'robot_platform': record['robot_platform'],
            'task': record['task'], 'model': record['model_id'], 'input_method': record['input_method'], 'input': record['input_label'],
            'input_validation': record['input_validation'], 'status': record['health_status'],
            'predicted_category': reg.display_class(record['dataset_id'], record['task'], record['predicted_category']) if record['predicted_category'] is not None else '',
            'confidence': record['confidence'], 'anomaly_result': record['anomaly_status'], 'anomaly_score': anomaly.get('score'), 'anomaly_threshold': anomaly.get('threshold'),
            'severity_index': severity.get('index'), 'severity_status': record['severity_status'],
            'anomaly_percentile': (anomaly.get('percentile') or {}).get('percentile'),
            'calibrated_confidence': (record.get('uncertainty') or {}).get('calibrated_confidence'),
            'prediction_set_90': '; '.join(map(str, (record.get('uncertainty') or {}).get('prediction_set_display') or []))}
