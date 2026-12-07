"""Phase 11 uncertainty outputs: calibrated confidence, conformal prediction sets and anomaly-score percentiles.

Frozen models are never changed. The calibrators (one temperature and one conformal threshold per model) and the
anomaly reference quantiles were fitted on validation data by phase11/calibration.py and phase11/anomaly_reference.py
and are read from models/saved/phase11/. If those files are missing, every output here is NOT EVALUATED.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from dashboard.config import ROOT
from dashboard.services import model_service, registry_service as reg

CAL_FILE = ROOT / 'models' / 'saved' / 'phase11' / 'calibration.json'
REF_FILE = ROOT / 'models' / 'saved' / 'phase11' / 'anomaly_reference.json'
RESULTS = ROOT / 'reports' / 'phase11_artifacts' / 'expC_calibration_conformal.csv'
SINGLE, AMBIGUOUS, EMPTY = 'SINGLE CLASS', 'AMBIGUOUS', 'NO CLASS'


@lru_cache(maxsize=1)
def calibrators() -> dict:
    return json.loads(CAL_FILE.read_text())['models'] if CAL_FILE.exists() else {}


@lru_cache(maxsize=1)
def anomaly_references() -> dict:
    return json.loads(REF_FILE.read_text())['detectors'] if REF_FILE.exists() else {}


@lru_cache(maxsize=1)
def test_results() -> pd.DataFrame:
    return pd.read_csv(RESULTS).set_index('model') if RESULTS.exists() else pd.DataFrame()


def key(dataset_id: str, task: str) -> str:
    return f'{dataset_id}:{task}'


def temper(p: np.ndarray, t: float) -> np.ndarray:
    z = np.log(np.clip(p, 1e-12, 1)) / t
    z -= z.max()
    e = np.exp(z)
    return e / e.sum()


def probabilities(dataset_id: str, task: str, observation, platform: str | None = None) -> tuple[list, np.ndarray] | None:
    """Full class-probability vector from the same SHA-verified frozen model the prediction used."""
    if dataset_id == reg.UCI:
        return None
    bundle = model_service.load_bundle(dataset_id, task)
    if dataset_id == reg.HANDOVER:
        from health_monitoring.unified_interface import extract_handover_features, handover_feature_names, HANDOVER_TASKS
        values = extract_handover_features(observation['wrench'], observation['timestamps'])
        row = pd.DataFrame([dict(zip(handover_feature_names(), values))]).assign(robot=platform, task=HANDOVER_TASKS[observation['handover_task']])
        model = bundle['main']
        return list(model.classes_), model.predict_proba(row)[0]
    if 'pipeline' not in bundle or not hasattr(bundle['pipeline'], 'predict_proba'):
        return None
    x = np.array([[float(observation[f]) for f in bundle['features']]], dtype=np.float32)
    return list(bundle['pipeline'].classes_), bundle['pipeline'].predict_proba(x)[0]


def assess(dataset_id: str, task: str, classes: list, probs: np.ndarray) -> dict:
    """Calibrated top-class probability and the 90% conformal prediction set."""
    cal = calibrators().get(key(dataset_id, task))
    if cal is None:
        return {'status': 'NOT EVALUATED', 'note': 'No Phase 11 calibrator exists for this model.'}
    pc = temper(np.asarray(probs, dtype=float), float(cal['temperature']))
    q = np.asarray(cal.get('mondrian_qhat') or [cal['conformal_qhat']] * len(pc), dtype=float)  # class-conditional thresholds
    members = [classes[i] for i in np.where(1 - pc <= q)[0]]
    status = SINGLE if len(members) == 1 else EMPTY if not members else AMBIGUOUS
    measured = test_results().get('mondrian_test_coverage', pd.Series(dtype=float)).get(key(dataset_id, task)) if not test_results().empty else None
    note = (f"Temperature {cal['temperature']:.3f} fitted on validation data. The set is built to contain the true class about "
            f"{100 * (1 - cal['conformal_alpha']):.0f}% of the time for every class (class-conditional conformal) when new data resemble the validation data.")
    if measured is not None and not np.isnan(measured):
        note += f' Measured test coverage: {measured:.1%}.'
    return {'status': status, 'calibrated_confidence': float(pc.max()), 'prediction_set': members, 'set_size': len(members),
            'coverage_target': 1 - float(cal['conformal_alpha']), 'temperature': float(cal['temperature']), 'measured_test_coverage': measured, 'note': note}


def anomaly_percentile(dataset_id: str, task: str, score: float) -> dict | None:
    """Share (0-100) of held-out NORMAL recordings whose anomaly score was lower. A rank, not damage."""
    ref = anomaly_references().get(key(dataset_id, task))
    if ref is None or score is None:
        return None
    q = np.asarray(ref['quantiles'], dtype=float)
    pct = float(np.interp(float(score), q, np.arange(101), left=0, right=100))
    return {'percentile': pct, 'reference': ref['reference'], 'n_reference': ref['n_reference']}
