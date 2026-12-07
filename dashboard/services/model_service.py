"""Load the frozen models through the existing Phase 5, 7 and 8A interfaces.

The dashboard never fits, refits or edits a model. Every model is checked against its recorded
SHA-256 before use, and a failed check blocks the model instead of substituting another one.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from dashboard.config import ROOT
from dashboard.services import registry_service as reg

AVAILABLE, MISSING, INTEGRITY_FAILED, LOAD_ERROR = 'AVAILABLE', 'MISSING', 'INTEGRITY CHECK FAILED', 'LOAD ERROR'


@lru_cache(maxsize=1)
def interface():
    """The existing multi-dataset entry point (health_monitoring.registry_interface)."""
    from health_monitoring.registry_interface import MultiDatasetPredictionInterface
    return MultiDatasetPredictionInterface()


@lru_cache(maxsize=64)
def _sha256(path: str, mtime: float) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def file_sha256(path: Path) -> str:
    return _sha256(str(path), path.stat().st_mtime)


def _expected_sha(info: reg.TaskInfo) -> str | None:
    if info.dataset_id == reg.HANDOVER:
        manifest = ROOT / 'models' / 'saved' / 'phase7' / 'frozen_manifest.json'
        return json.loads(manifest.read_text())['bundle_sha256'] if manifest.exists() else None
    return info.model_sha256


def model_status(dataset_id: str, task: str) -> dict:
    """Check presence and integrity of the registered model file without loading it."""
    try:
        info = reg.task(dataset_id, task)
    except KeyError as exc:
        return {'status': LOAD_ERROR, 'message': str(exc.args[0])}
    path = ROOT / info.model_path
    if not path.exists():
        return {'status': MISSING, 'message': f'Registered model file is missing: {info.model_path}', 'path': info.model_path}
    expected = _expected_sha(info)
    if expected and file_sha256(path) != expected:
        return {'status': INTEGRITY_FAILED, 'message': f'{info.model_path} does not match its recorded SHA-256, so it will not be used.', 'path': info.model_path}
    return {'status': AVAILABLE, 'message': 'File present and SHA-256 matches the registry.' if expected else 'File present.', 'path': info.model_path, 'sha256': expected}


def load_bundle(dataset_id: str, task: str):
    """Return the loaded model bundle through the interface that already serves it."""
    status = model_status(dataset_id, task)
    if status['status'] != AVAILABLE:
        raise RuntimeError(status['message'])
    api = interface()
    if dataset_id == reg.UCI:
        return api.unified.uci_engine.load_bundle(task)
    if dataset_id == reg.HANDOVER:
        loaded = api.unified._load_handover_model()
        if loaded is None:
            raise RuntimeError('The Handover bundle did not pass its frozen-manifest check.')
        return {'main': loaded[0], 'model_id': loaded[1]}
    return api.features._bundle(api.registry.task(dataset_id, task))


def feature_names(dataset_id: str, task: str) -> list[str]:
    """Model input features in their registered order (empty for raw-signal datasets)."""
    if dataset_id == reg.UCI:
        return list(load_bundle(dataset_id, task)['feature_names'])
    if dataset_id == reg.HANDOVER:
        from handover.model_pipeline import MODEL_FEATURES
        return list(MODEL_FEATURES)
    return list(load_bundle(dataset_id, task)['features'])


def model_details(dataset_id: str, task: str) -> dict:
    """Facts about the served model, read from the bundle and the registry."""
    info = reg.task(dataset_id, task)
    details = {'Model identifier': info.model_id, 'Algorithm': info.algorithm, 'Model file': info.model_path, 'Interface': info.interface,
               'Validation method': info.validation_method, 'Task type': info.task_type}
    try:
        bundle = load_bundle(dataset_id, task)
    except Exception as exc:  # noqa: BLE001 - reported to the user, never hidden
        details['Load status'] = f'{LOAD_ERROR}: {exc}'
        return details
    if dataset_id == reg.UCI:
        details.update({'Model identifier': bundle['model_id'], 'Algorithm': bundle['candidate'].get('algorithm') if isinstance(bundle.get('candidate'), dict) else str(bundle.get('candidate')),
                        'Feature representation': bundle['representation'], 'Features': len(bundle['feature_names']), 'Classes': ', '.join(map(str, bundle['classes'])),
                        'Confidence type': bundle['confidence_type'], 'Training records': bundle['training_records'],
                        'Anomaly detector': f"{bundle['anomaly']['method']} ({bundle['anomaly']['threshold_policy']}, threshold {bundle['anomaly']['threshold']:.4f})"})
    elif dataset_id == reg.HANDOVER:
        manifest = json.loads((ROOT / 'models' / 'saved' / 'phase7' / 'frozen_manifest.json').read_text())
        details.update({'Model identifier': manifest['model_id'], 'Algorithm': manifest['selected_candidate']['algorithm'], 'Scaling': manifest['selected_candidate']['scaling'],
                        'Features': manifest['feature_count'], 'Training trials': manifest['training_trials'], 'Validation trials': manifest['validation_trials'],
                        'Classes': 'success, no approach, no grasp (R2H) / no release (H2R), drop'})
    else:
        details.update({'Features': len(bundle['features']), 'Algorithm': bundle['algorithm']})
        if 'classes' in bundle:
            details['Classes'] = ', '.join(map(str, bundle['classes']))
        if 'threshold' in bundle:
            details['Decision threshold'] = f"{bundle['threshold']:.4f} (95th percentile of normal validation scores)"
        if bundle.get('params'):
            details['Parameters'] = json.dumps(bundle['params'])
    return details


def detector_threshold(dataset_id: str, task: str) -> float | None:
    bundle = load_bundle(dataset_id, task)
    if dataset_id == reg.UCI:
        return float(bundle['anomaly']['threshold'])
    return float(bundle['threshold']) if 'threshold' in bundle else None
