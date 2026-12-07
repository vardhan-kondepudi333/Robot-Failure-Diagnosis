"""Common prediction interface over dataset-specific pipelines.

UCI and Handover recordings have incompatible formats, so each dataset keeps its own
pipeline. The interface never produces a prediction when no validated model exists.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from handover import DATASET_SOURCE
from handover.dataset_loader import BLOCKED_MESSAGE
from handover.feature_extraction import HandoverInputError, extract_features as extract_handover_features, feature_names as handover_feature_names
from handover.label_parser import OUTCOME_NAMES, ROBOTS as HANDOVER_ROBOTS
from health_monitoring.prediction_engine import SUPPORTED_TASKS, RobotHealthEngine

HANDOVER_MODEL_DIR = Path(__file__).resolve().parents[1] / 'models' / 'saved' / 'phase7'
HANDOVER_SCOPE = ('Classifies a completed handover recording from wrench signals. It does not predict failures in advance. '
                  'Confidence is an uncalibrated classifier probability, and wrench units are undocumented.')

DATASET_UCI = 'UCI_ROBOT_EXECUTION_FAILURES'
DATASET_HANDOVER = 'HANDOVER_FAILURE_DETECTION'
DATASET_VERSIONS = {DATASET_UCI: 'UCI Robot Execution Failures, donated 1999 (LP1-LP5, Phase 5 processing)',
                    DATASET_HANDOVER: f'Handover Failure Detection Dataset ({DATASET_SOURCE})'}
HANDOVER_TASKS = {'R2H': 'robot to human handover', 'H2R': 'human to robot handover',
                  'robot to human handover': 'robot to human handover', 'human to robot handover': 'human to robot handover'}
UCI_PLATFORM_VALUES = (None, 'unspecified')


@dataclass
class UnifiedPrediction:
    dataset: str | None
    dataset_version: str | None
    task: str | None
    robot_platform: str | None
    input_validation_status: str
    prediction_status: str
    predicted_failure_category: str | None = None
    prediction_confidence: float | None = None
    anomaly_score: float | None = None
    experimental_abnormality_severity: float | None = None
    important_sensor_features: list = field(default_factory=list)
    model_identifier: str | None = None
    execution_status: str | None = None
    message: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class UnifiedHealthInterface:
    def __init__(self, uci_engine: RobotHealthEngine | None = None, handover_model_dir=HANDOVER_MODEL_DIR):
        self.uci_engine = uci_engine or RobotHealthEngine()
        self.handover_model_dir = Path(handover_model_dir)
        self._handover = None

    def _load_handover_model(self):
        """Return (model, model_id) only when the bundle matches its frozen manifest."""
        if self._handover is None:
            manifest_path, bundle_path = self.handover_model_dir / 'frozen_manifest.json', self.handover_model_dir / 'handover_models.joblib'
            if not (manifest_path.exists() and bundle_path.exists()):
                return None
            manifest = json.loads(manifest_path.read_text())
            if hashlib.sha256(bundle_path.read_bytes()).hexdigest() != manifest['bundle_sha256']:
                return None
            self._handover = (joblib.load(bundle_path)['main'], manifest['model_id'])
        return self._handover

    def predict(self, dataset, task, observation, robot_platform=None, model_id=None) -> UnifiedPrediction:
        """Route one observation to its dataset-specific pipeline."""
        if dataset == DATASET_UCI:
            return self._predict_uci(task, observation, robot_platform, model_id)
        if dataset == DATASET_HANDOVER:
            return self._predict_handover(task, observation, robot_platform, model_id)
        return UnifiedPrediction(dataset if isinstance(dataset, str) else None, None, None, None, 'REJECTED', 'REJECTED',
                                 message=f'Unsupported dataset {dataset!r}. Supported datasets: {DATASET_UCI}, {DATASET_HANDOVER}.')

    def _predict_uci(self, task, observation, robot_platform, model_id) -> UnifiedPrediction:
        version = DATASET_VERSIONS[DATASET_UCI]
        task_name = task if isinstance(task, str) else None
        if robot_platform not in UCI_PLATFORM_VALUES:
            return UnifiedPrediction(DATASET_UCI, version, task_name, str(robot_platform), 'REJECTED', 'REJECTED',
                                     message=f'Unsupported robot platform {robot_platform!r}. The UCI documentation names no platform, so use None or "unspecified".')
        report = self.uci_engine.assess(task, observation)
        if report.error:
            return UnifiedPrediction(DATASET_UCI, version, report.task, robot_platform, report.data_validation_status, 'REJECTED', message=report.error)
        if model_id is not None and model_id != report.model_identifier:
            return UnifiedPrediction(DATASET_UCI, version, report.task, robot_platform, report.data_validation_status, 'REJECTED',
                                     message=f'Unknown model {model_id!r} for {report.task}. Available model: {report.model_identifier}.')
        return UnifiedPrediction(DATASET_UCI, version, report.task, robot_platform, report.data_validation_status, 'COMPLETED',
                                 predicted_failure_category=report.predicted_failure_category, prediction_confidence=report.prediction_confidence,
                                 anomaly_score=report.anomaly_score, experimental_abnormality_severity=report.abnormality_severity_index,
                                 important_sensor_features=report.important_features, model_identifier=report.model_identifier,
                                 execution_status=report.execution_status, message='; '.join(report.warnings) or None)

    def _predict_handover(self, task, observation, robot_platform, model_id) -> UnifiedPrediction:
        version = DATASET_VERSIONS[DATASET_HANDOVER]
        task_name = task if isinstance(task, str) else None
        def rejected(message):
            return UnifiedPrediction(DATASET_HANDOVER, version, task_name, robot_platform if isinstance(robot_platform, str) else None, 'REJECTED', 'REJECTED', message=message)
        if not isinstance(task, str) or task not in HANDOVER_TASKS:
            return rejected(f'Unsupported Handover task {task!r}. Supported tasks: R2H, H2R.')
        if robot_platform not in HANDOVER_ROBOTS:
            return rejected(f'Unsupported robot platform {robot_platform!r}. Supported platforms: {", ".join(HANDOVER_ROBOTS)}.')
        if not isinstance(observation, dict) or not {'wrench', 'timestamps'} <= set(observation):
            return rejected('A Handover observation must be a dictionary with wrench and timestamps.')
        try:
            values = extract_handover_features(observation['wrench'], observation['timestamps'])
        except HandoverInputError as exc:
            return rejected(str(exc))
        if (np.ptp(np.asarray(observation['wrench'], dtype=np.float64), axis=0) == 0).all():
            return rejected('All wrench channels are constant, so the recording has no usable signal.')
        full_task = HANDOVER_TASKS[task]
        loaded = self._load_handover_model()
        if loaded is None:
            return UnifiedPrediction(DATASET_HANDOVER, version, full_task, robot_platform, 'VALID', 'BLOCKED', model_identifier=None,
                                     message=f'{BLOCKED_MESSAGE}. No validated Handover model exists, so no prediction was produced.')
        model, identifier = loaded
        if model_id is not None and model_id != identifier:
            return rejected(f'Unknown model {model_id!r}. Available model: {identifier}.')
        row = pd.DataFrame([dict(zip(handover_feature_names(), values))]).assign(robot=robot_platform, task=full_task)
        probabilities = model.predict_proba(row)[0]
        outcome = int(model.classes_[int(probabilities.argmax())])
        signals = [f'{e["signal"]} (effect {e["effect"]:+.3f})' for e in model.explain_signals(row)]
        return UnifiedPrediction(DATASET_HANDOVER, version, full_task, robot_platform, 'VALID', 'COMPLETED', predicted_failure_category=OUTCOME_NAMES[full_task][outcome],
                                 prediction_confidence=float(probabilities.max()), important_sensor_features=signals, model_identifier=identifier,
                                 execution_status='HANDOVER_SUCCESS' if outcome == 0 else 'HANDOVER_FAILURE', message=HANDOVER_SCOPE)


__all__ = ['UnifiedHealthInterface', 'UnifiedPrediction', 'DATASET_UCI', 'DATASET_HANDOVER', 'SUPPORTED_TASKS']
