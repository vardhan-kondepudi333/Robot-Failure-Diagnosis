"""Unified prediction engine: validate a sensor window, then run every fitted component."""
from __future__ import annotations

import numbers
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from explainable_ai.local_explanation import occlusion_explanation
from feature_engineering.corrected_features import extract_features
from health_monitoring.robot_health import HealthReport
from severity_estimation.severity_index import ExperimentalAbnormalitySeverityIndex

ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_TASKS = ('LP1', 'LP2', 'LP3', 'LP4', 'LP5')


class InputValidationError(ValueError):
    """Raised when a request cannot be scored safely."""


def parse_sensor_values(values) -> np.ndarray:
    """Convert a flat 90-value vector or 15x6 nested sequence into a (15, 6) array."""
    if values is None:
        raise InputValidationError('Sensor values are missing.')
    try:
        raw = np.asarray(values, dtype=object)
    except ValueError as exc:
        raise InputValidationError('Sensor values must form a 90-value vector or a 15x6 matrix.') from exc
    if raw.shape not in ((90,), (15, 6)):
        raise InputValidationError(f'Expected 90 values or a 15x6 matrix, received shape {raw.shape}.')
    for item in raw.ravel():
        if item is None:
            raise InputValidationError('Sensor values contain missing entries.')
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, numbers.Real):
            raise InputValidationError(f'Sensor values must be numeric; received {item!r}.')
    array = raw.astype(np.float64)
    if not np.isfinite(array).all():
        raise InputValidationError('Sensor values contain NaN or infinite entries.')
    return array.reshape(15, 6)


class RobotHealthEngine:
    def __init__(self, model_dir=None):
        self.model_dir = Path(model_dir) if model_dir else ROOT / 'models' / 'saved' / 'phase5'
        self._bundles = {}
        self._severity = ExperimentalAbnormalitySeverityIndex()
        self._class_recall = self._load_class_recall()

    @staticmethod
    def _load_class_recall() -> dict:
        path = ROOT / 'reports' / 'phase5_artifacts' / 'nested_class_recall.csv'
        if not path.exists():
            return {}
        table = pd.read_csv(path)
        return {(r.task, r.label): float(r.recall) for r in table.itertuples()}

    def load_bundle(self, task: str) -> dict:
        if task not in self._bundles:
            path = self.model_dir / f'{task.lower()}_final_bundle.joblib'
            if not path.exists():
                raise FileNotFoundError(f'No fitted model bundle at {path}. Run: python -m models.final_model_selection')
            self._bundles[task] = joblib.load(path)
        return self._bundles[task]

    @staticmethod
    def _rejected(task, message: str, metadata=None) -> HealthReport:
        return HealthReport(task=task, data_validation_status='REJECTED', execution_status='NOT ASSESSED', error=message,
                            recommendation='Correct the input and resubmit. No prediction was produced.',
                            robot_metadata=dict(metadata or {}))

    def assess(self, task, sensor_values, metadata: dict | None = None) -> HealthReport:
        """Assess one window. Invalid requests return a REJECTED report with no prediction."""
        normalised = task.strip().upper() if isinstance(task, str) else task
        if normalised not in SUPPORTED_TASKS:
            return self._rejected(task if isinstance(task, str) else None, f'Unknown LP task {task!r}. Supported tasks: {", ".join(SUPPORTED_TASKS)}.', metadata)
        if metadata is not None and not isinstance(metadata, dict):
            return self._rejected(normalised, 'Robot metadata must be a dictionary.')
        try:
            matrix = parse_sensor_values(sensor_values)
        except InputValidationError as exc:
            return self._rejected(normalised, str(exc), metadata)
        bundle = self.load_bundle(normalised)
        expected = (metadata or {}).get('expected_failure_category')
        if expected is not None and expected not in bundle['classes']:
            return self._rejected(normalised, f'Unsupported failure category {expected!r} for {normalised}. Supported categories: {", ".join(bundle["classes"])}.', metadata)
        return self._score(normalised, matrix, bundle, metadata or {})

    def _score(self, task: str, matrix: np.ndarray, bundle: dict, metadata: dict) -> HealthReport:
        X = extract_features(matrix, bundle['representation'])
        pipeline = bundle['pipeline']
        predicted = str(pipeline.predict(X)[0])
        scorer = bundle['confidence_model'] or pipeline
        classes = [str(c) for c in scorer.classes_]
        class_index = classes.index(predicted)
        confidence = float(scorer.predict_proba(X)[0, class_index])

        anomaly = bundle['anomaly']
        scaled = anomaly['scaler'].transform(extract_features(matrix, anomaly['representation']))
        anomaly_score = float(anomaly['detector'].score_samples(scaled)[0])
        flagged = anomaly_score > anomaly['threshold']

        severity = float(self._severity.score(matrix)[0])
        reference = bundle['severity_normal_reference']
        explanation = occlusion_explanation(scorer.predict_proba, X[0], bundle['feature_names'], bundle['normal_feature_median'], class_index)
        channels = list(dict.fromkeys(c for item in explanation for c in item['sensor_channels']))

        low, high = bundle['sensor_range']
        warnings = []
        outside = (matrix < low) | (matrix > high)
        if outside.any():
            warnings.append(f'{int(outside.sum())} of 90 values are outside the sensor range seen in {task} training data; treat this result with caution.')

        classifier_abnormal = predicted != bundle['normal_label']
        if classifier_abnormal and flagged:
            status = 'ABNORMAL'
            advice = 'Inspect the relevant robot execution and sensor measurements.'
        elif not classifier_abnormal and not flagged:
            status = 'NORMAL'
            advice = 'No abnormal pattern was identified in this window. Continue routine monitoring.'
        else:
            status = 'REVIEW REQUIRED'
            advice = 'The classifier and anomaly detector disagree. Review this execution manually before relying on either output.'

        return HealthReport(
            task=task, data_validation_status='VALID WITH WARNINGS' if warnings else 'VALID', execution_status=status,
            predicted_failure_category=predicted, prediction_confidence=confidence, confidence_type=bundle['confidence_type'],
            validated_class_recall=self._class_recall.get((task, predicted), float('nan')),
            anomaly_status='ANOMALOUS' if flagged else 'WITHIN NORMAL THRESHOLD', anomaly_score=anomaly_score,
            anomaly_threshold=float(anomaly['threshold']), abnormality_severity_index=severity,
            severity_reference_percentile=self._severity.reference_percentile(severity, reference),
            severity_description=self._severity.describe(severity, reference), important_features=explanation,
            important_sensor_channels=channels, model_identifier=bundle['model_id'], warnings=warnings, recommendation=advice,
            robot_metadata=dict(metadata),
        )
