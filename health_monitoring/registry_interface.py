"""Find the right model for a dataset and task through the central dataset registry.

Separate dataset models are never combined. Each request is routed to exactly one registered model.
UCI and Handover requests are passed to the existing unified interface without changing it.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np

from additional_datasets.dataset_profiles import signal_group

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / 'data' / 'metadata' / 'dataset_registry.json'


class UnsupportedDatasetError(KeyError):
    """Raised for a dataset that is not in the registry."""


class UnsupportedTaskError(KeyError):
    """Raised for a task the dataset does not support."""


class InvalidObservationError(ValueError):
    """Raised when an observation does not match the registered feature schema."""


class DatasetRegistry:
    def __init__(self, path=REGISTRY_PATH):
        self.path = Path(path)
        data = json.loads(self.path.read_text(encoding='utf-8'))
        self.entries, self.candidates = data['datasets'], data.get('candidates', {})

    def dataset_ids(self) -> list[str]:
        return sorted(self.entries)

    def integrated_dataset_ids(self) -> list[str]:
        return sorted(k for k, v in self.entries.items() if v['status'] == 'INTEGRATED')

    def dataset(self, dataset_id: str) -> dict:
        if dataset_id not in self.entries:
            raise UnsupportedDatasetError(f'Unsupported dataset {dataset_id!r}. Registered datasets: {", ".join(self.dataset_ids())}.')
        return self.entries[dataset_id]

    def task(self, dataset_id: str, task: str) -> dict:
        tasks = self.dataset(dataset_id)['supported_tasks']
        if task not in tasks:
            raise UnsupportedTaskError(f'Task {task!r} is not supported for {dataset_id}. Supported tasks: {", ".join(sorted(tasks))}.')
        return tasks[task]


class RegistryPredictionInterface:
    """Validate one feature observation and score it with the registered model."""

    def __init__(self, registry: DatasetRegistry | None = None, root=ROOT):
        self.registry = registry or DatasetRegistry()
        self.root = Path(root)
        self._bundles: dict[str, dict] = {}

    def _bundle(self, entry: dict) -> dict:
        relative = entry['model_path']
        if relative not in self._bundles:
            path = self.root / relative
            if not path.exists():
                raise FileNotFoundError(f'Registered model is missing: {relative}')
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry['model_sha256']:
                raise ValueError(f'Registered model failed its integrity check: {relative}')
            self._bundles[relative] = joblib.load(path)
        return self._bundles[relative]

    @staticmethod
    def _vector(observation, features: list[str]) -> np.ndarray:
        if not isinstance(observation, dict):
            raise InvalidObservationError('An observation must be a dictionary of feature names and numbers.')
        missing, extra = sorted(set(features) - set(observation)), sorted(set(observation) - set(features))
        if missing or extra:
            raise InvalidObservationError(f'Observation does not match the schema: {len(missing)} missing and {len(extra)} unexpected features.')
        values = []
        for name in features:
            value = observation[name]
            if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not math.isfinite(float(value)):
                raise InvalidObservationError(f'Feature {name!r} must be a finite number.')
            values.append(float(value))
        return np.asarray(values, dtype=np.float32)[None, :]

    def predict(self, dataset_id: str, task: str, observation) -> dict:
        entry = self.registry.task(dataset_id, task)
        if entry.get('interface') != 'registry_model':
            raise UnsupportedTaskError(f'{dataset_id}/{task} is served by {entry.get("interface")}, not by the feature registry interface.')
        bundle = self._bundle(entry)
        x = self._vector(observation, bundle['features'])
        result = {'dataset_id': dataset_id, 'task': task, 'model_path': entry['model_path'], 'algorithm': bundle['algorithm'], 'status': 'COMPLETED', 'limitations': self.registry.dataset(dataset_id)['limitations']}
        if entry['task_type'] == 'anomaly_detection':
            score = float(-bundle['detector'].score_samples(bundle['preprocessor'].transform(x))[0])
            return {**result, 'anomaly_score': score, 'threshold': bundle['threshold'], 'is_anomaly': score > bundle['threshold']}
        return {**result, 'predicted_class': str(bundle['pipeline'].predict(x)[0])}

    def explain(self, dataset_id: str, entry: dict, x: np.ndarray, top: int = 5) -> list[dict]:
        """Replace one signal's features with training medians and measure how much the output changes."""
        bundle = self._bundle(entry)
        features = bundle['features']
        if entry['task_type'] == 'anomaly_detection':
            medians, output = bundle['preprocessor'][0].statistics_, lambda v: float(-bundle['detector'].score_samples(bundle['preprocessor'].transform(v))[0])
        else:
            model = bundle['pipeline']
            if not hasattr(model, 'predict_proba'):
                return []
            chosen = int(np.argmax(model.predict_proba(x)[0]))
            medians, output = model[0].statistics_, lambda v: float(model.predict_proba(v)[0][chosen])
        base, effects = output(x), {}
        for index, name in enumerate(features):
            effects.setdefault(signal_group(dataset_id, name), []).append(index)
        scored = []
        for group, indices in effects.items():
            changed = x.copy(); changed[0, indices] = medians[indices]
            scored.append({'signal': group, 'effect': base - output(changed)})
        return sorted(scored, key=lambda e: abs(e['effect']), reverse=True)[:top]


class MultiDatasetPredictionInterface:
    """One entry point for every integrated dataset. Each request is answered by exactly one registered pipeline."""

    def __init__(self, registry: DatasetRegistry | None = None, root=ROOT, unified=None):
        self.registry = registry or DatasetRegistry()
        self.features = RegistryPredictionInterface(self.registry, root)
        self._unified = unified

    @property
    def unified(self):
        if self._unified is None:
            from health_monitoring.unified_interface import UnifiedHealthInterface
            self._unified = UnifiedHealthInterface()
        return self._unified

    def _base(self, dataset_id, task, entry=None, dataset=None) -> dict:
        return {'dataset_id': dataset_id, 'dataset_version': (dataset or {}).get('dataset_version'), 'task': task, 'model_id': (entry or {}).get('model_id'), 'model_version': (entry or {}).get('model_version'),
                'input_validation_status': 'REJECTED', 'prediction_status': 'REJECTED', 'predicted_class': None, 'prediction_confidence': None, 'anomaly_result': None,
                'severity_index': None, 'severity_status': 'NOT SUPPORTED', 'important_features': [], 'limitations': (dataset or {}).get('limitations', []), 'message': None}

    def predict(self, dataset_id: str, task: str, observation, robot_platform=None, model_id=None) -> dict:
        try:
            dataset = self.registry.dataset(dataset_id); entry = self.registry.task(dataset_id, task)
        except (UnsupportedDatasetError, UnsupportedTaskError) as exc:
            return {**self._base(dataset_id, task), 'message': str(exc.args[0])}
        out = self._base(dataset_id, task, entry, dataset)
        if entry['interface'] == 'unified_interface':
            return self._delegate(out, dataset_id, task, observation, robot_platform, model_id)
        if model_id is not None and model_id != entry['model_id']:
            return {**out, 'message': f'Unknown model {model_id!r}. Registered model: {entry["model_id"]}.'}
        if robot_platform is not None and robot_platform != dataset['robot_platform']:
            return {**out, 'message': f'Robot platform {robot_platform!r} does not match this dataset ({dataset["robot_platform"]}).'}
        try:
            bundle = self.features._bundle(entry)
            x = self.features._vector(observation, bundle['features'])
        except InvalidObservationError as exc:
            return {**out, 'message': str(exc)}
        except (FileNotFoundError, ValueError) as exc:
            return {**out, 'input_validation_status': 'VALID', 'prediction_status': 'BLOCKED', 'message': str(exc)}
        out.update({'input_validation_status': 'VALID', 'prediction_status': 'COMPLETED', 'important_features': self.features.explain(dataset_id, entry, x)})
        if entry['task_type'] == 'anomaly_detection':
            score = float(-bundle['detector'].score_samples(bundle['preprocessor'].transform(x))[0])
            out['anomaly_result'] = {'anomaly_score': score, 'threshold': bundle['threshold'], 'is_anomaly': score > bundle['threshold']}
            out['message'] = 'Anomaly score is relative to this dataset only.'
        else:
            model = bundle['pipeline']
            out['predicted_class'] = str(model.predict(x)[0])
            out['prediction_confidence'] = float(np.max(model.predict_proba(x)[0])) if hasattr(model, 'predict_proba') else None
            out['message'] = 'Confidence is an uncalibrated classifier probability.' if out['prediction_confidence'] is not None else 'This model does not provide a probability.'
        return out

    def _delegate(self, out, dataset_id, task, observation, robot_platform, model_id) -> dict:
        from health_monitoring.unified_interface import DATASET_HANDOVER, DATASET_UCI
        if dataset_id == 'uci_robot_execution_failures':
            result = self.unified.predict(DATASET_UCI, task, observation, robot_platform=robot_platform, model_id=model_id)
        else:
            if not isinstance(observation, dict) or 'handover_task' not in observation:
                return {**out, 'message': 'A Handover observation needs wrench, timestamps and handover_task (R2H or H2R).'}
            result = self.unified.predict(DATASET_HANDOVER, observation['handover_task'], {k: v for k, v in observation.items() if k != 'handover_task'}, robot_platform=robot_platform, model_id=model_id)
        anomaly = {'anomaly_score': result.anomaly_score} if result.anomaly_score is not None else None
        return {**out, 'model_id': result.model_identifier or out['model_id'], 'input_validation_status': result.input_validation_status, 'prediction_status': result.prediction_status, 'predicted_class': result.predicted_failure_category,
                'prediction_confidence': result.prediction_confidence, 'anomaly_result': anomaly, 'severity_index': result.experimental_abnormality_severity,
                'severity_status': 'EXPERIMENTAL' if result.experimental_abnormality_severity is not None else 'NOT SUPPORTED', 'important_features': result.important_sensor_features, 'message': result.message}
