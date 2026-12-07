"""Validate uploaded or typed sensor input and route it to the correct dataset preprocessing.

Uploaded files are parsed as plain CSV text. They are never executed, unpickled or evaluated.
Each dataset uses the preprocessing functions of its own module, so no dataset's preprocessing
is ever applied to another dataset.
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from dashboard.config import MAX_BATCH_ROWS, MAX_RAW_ROWS, MAX_UPLOAD_BYTES, MAX_UPLOAD_MB
from dashboard.services import registry_service as reg

VALID, VALID_WARN, REJECTED = 'VALID', 'VALID WITH WARNINGS', 'REJECTED'
UCI_CHANNELS = ('Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz')
HANDOVER_COLUMNS = ('timestamp_s', 'Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz')
ALLOWED_EXTENSIONS = ('.csv', '.txt')


class InputRejected(ValueError):
    """Raised when input cannot be used. The message is shown to the user."""

    def __init__(self, message: str, report: 'ValidationReport | None' = None):
        super().__init__(message)
        self.report = report


@dataclass
class ValidationReport:
    dataset_id: str
    task: str | None
    input_method: str
    checks: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    preprocessing: str = ''

    def check(self, name: str, passed: bool, detail: str) -> bool:
        self.checks.append({'check': name, 'result': 'PASS' if passed else 'FAIL', 'detail': detail})
        return passed

    def fail(self, name: str, detail: str):
        self.check(name, False, detail)
        raise InputRejected(detail, self)

    @property
    def status(self) -> str:
        if any(c['result'] == 'FAIL' for c in self.checks):
            return REJECTED
        return VALID_WARN if self.warnings else VALID

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.checks, columns=['check', 'result', 'detail'])

    def summary(self) -> str:
        failed = [c['detail'] for c in self.checks if c['result'] == 'FAIL']
        return failed[0] if failed else ('; '.join(self.warnings) if self.warnings else 'All checks passed.')


@dataclass
class PreparedInput:
    """One or more observations ready for the prediction interface."""
    dataset_id: str
    task: str
    observations: list
    row_labels: list
    report: ValidationReport
    platform: str | None = None
    signal_preview: pd.DataFrame | None = None


# ---------------------------------------------------------------------------------------------
# File reading
# ---------------------------------------------------------------------------------------------
def read_csv_upload(name: str, payload: bytes, report: ValidationReport, header='infer') -> pd.DataFrame:
    """Parse an uploaded CSV safely. Only numeric content is accepted later by each parser."""
    if not name.lower().endswith(ALLOWED_EXTENSIONS):
        report.fail('File type', f'Unsupported file type for {name!r}. Upload a .csv file.')
    report.check('File type', True, f'{name} accepted as CSV text.')
    if len(payload) == 0:
        report.fail('File size', 'The uploaded file is empty.')
    if len(payload) > MAX_UPLOAD_BYTES:
        report.fail('File size', f'File is {len(payload) / 1e6:.1f} MB; the limit is {MAX_UPLOAD_MB:.0f} MB.')
    report.check('File size', True, f'{len(payload) / 1024:.1f} KB (limit {MAX_UPLOAD_MB:.0f} MB).')
    try:
        text = payload.decode('utf-8-sig')
    except UnicodeDecodeError:
        report.fail('Encoding', 'The file is not UTF-8 text. Binary files are not accepted.')
    if '\x00' in text:
        report.fail('Encoding', 'The file contains binary data and was not parsed.')
    try:
        frame = pd.read_csv(io.StringIO(text), header=header, sep=None, engine='python')
    except Exception as exc:  # noqa: BLE001 - parser errors are user errors
        report.fail('CSV structure', f'The file could not be parsed as CSV: {exc}')
    if frame.empty:
        report.fail('CSV structure', 'The CSV contains no data rows.')
    if len(frame) > MAX_RAW_ROWS:
        report.fail('CSV structure', f'The CSV has {len(frame)} rows; the limit is {MAX_RAW_ROWS}.')
    frame.columns = [str(c).strip() for c in frame.columns]
    report.check('CSV structure', True, f'{frame.shape[0]} rows x {frame.shape[1]} columns parsed.')
    return frame


def _numeric(frame: pd.DataFrame, report: ValidationReport, what: str) -> np.ndarray:
    converted = frame.apply(pd.to_numeric, errors='coerce')
    bad = converted.isna() & frame.notna()
    if bad.any().any():
        col = bad.any()[bad.any()].index[0]
        report.fail('Numeric values', f'{what}: column {col!r} contains non-numeric text (for example {frame.loc[bad[col], col].iloc[0]!r}).')
    missing = int(converted.isna().sum().sum())
    if missing:
        report.fail('Missing values', f'{what}: {missing} missing values. Missing sensor values are not imputed by the dashboard.')
    values = converted.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        report.fail('Missing values', f'{what}: values must be finite numbers (no inf).')
    report.check('Missing values', True, 'No missing or non-finite values.')
    return values


def check_identity(report: ValidationReport, dataset_id: str, task: str | None, platform: str | None) -> reg.DatasetInfo:
    """Validate the dataset identifier, task and robot platform against the registry."""
    try:
        info = reg.dataset(dataset_id)
    except KeyError:
        report.fail('Dataset identifier', f'{dataset_id!r} is not an integrated dataset.')
    report.check('Dataset identifier', True, f'{dataset_id} ({info.name}) is INTEGRATED in the registry.')
    if task is not None:
        if task not in [t.task for t in info.tasks]:
            report.fail('Task', f'Task {task!r} is not supported for {info.name}. Supported: {", ".join(t.task for t in info.tasks)}.')
        report.check('Task', True, f'{task} is a registered task.')
    if platform is not None and platform not in info.platforms:
        report.fail('Robot platform', f'Robot platform {platform!r} does not match {info.name} ({info.robot_platform}).')
    report.check('Robot platform', True, f'{platform or info.robot_platform} matches the registry.')
    return info


# ---------------------------------------------------------------------------------------------
# Dataset-specific parsers
# ---------------------------------------------------------------------------------------------
def parse_uci(values, report: ValidationReport) -> list:
    """Accept a 15 x 6 matrix (optionally with Fx..Tz headers) or one row of 90 values."""
    if isinstance(values, pd.DataFrame):
        frame = values
        named = [c for c in frame.columns if c in UCI_CHANNELS]
        if named and len(named) != 6:
            report.fail('Sensor dimensions', f'Expected channels {", ".join(UCI_CHANNELS)}; found {", ".join(named)}.')
        if len(named) == 6:
            if list(frame[list(UCI_CHANNELS)].columns) != list(frame[named].columns):
                report.warnings.append('Channel columns were reordered to Fx, Fy, Fz, Tx, Ty, Tz by name.')
            report.check('Feature order', True, 'Channels matched by name: Fx, Fy, Fz, Tx, Ty, Tz.')
            frame = frame[list(UCI_CHANNELS)]
        else:
            report.check('Feature order', True, 'No channel header found; columns are read in the documented order Fx, Fy, Fz, Tx, Ty, Tz.')
        matrix = _numeric(frame, report, 'UCI window')
    else:
        matrix = np.asarray(values, dtype=np.float64)
    if matrix.shape == (1, 90):
        matrix = matrix.reshape(15, 6)
    if matrix.shape != (15, 6):
        report.fail('Sensor dimensions', f'Expected 15 rows x 6 channels or 1 row of 90 values; received {matrix.shape[0]} x {matrix.shape[1] if matrix.ndim > 1 else 1}.')
    report.check('Sensor dimensions', True, '15 time steps x 6 force/torque channels.')
    if not np.isfinite(matrix).all():
        report.fail('Missing values', 'Window contains missing or non-finite values.')
    report.preprocessing = 'feature_engineering.corrected_features.extract_features (inside the Phase 5 RobotHealthEngine)'
    return matrix.tolist()


def _read_uci_headerless(name: str, payload: bytes, report: ValidationReport) -> pd.DataFrame:
    frame = read_csv_upload(name, payload, report, header='infer')
    if not any(c in UCI_CHANNELS for c in frame.columns):
        frame = read_csv_upload(name, payload, ValidationReport(report.dataset_id, report.task, report.input_method), header=None)
    return frame


def parse_handover(frame: pd.DataFrame, report: ValidationReport) -> dict:
    columns = [c for c in HANDOVER_COLUMNS if c in frame.columns]
    if len(columns) != len(HANDOVER_COLUMNS):
        missing = [c for c in HANDOVER_COLUMNS if c not in frame.columns]
        report.fail('Sensor dimensions', f'Handover CSV must have columns {", ".join(HANDOVER_COLUMNS)}; missing {", ".join(missing)}.')
    extra = [c for c in frame.columns if c not in HANDOVER_COLUMNS]
    if extra:
        report.warnings.append(f'Ignored {len(extra)} extra column(s): {", ".join(extra[:5])}.')
    report.check('Sensor dimensions', True, f'{len(frame)} samples x 6 wrench channels with timestamps.')
    report.check('Feature order', True, 'Columns matched by name (timestamp_s, Fx, Fy, Fz, Tx, Ty, Tz).')
    values = _numeric(frame[list(HANDOVER_COLUMNS)], report, 'Handover recording')
    report.preprocessing = 'handover.feature_extraction.extract_features (inside the Phase 7 UnifiedHealthInterface)'
    return {'timestamps': values[:, 0].tolist(), 'wrench': values[:, 1:].tolist()}


def parse_feature_rows(frame: pd.DataFrame, features: list[str], report: ValidationReport) -> tuple[list[dict], list]:
    """Engineered-feature CSV: header must contain exactly the registered feature names."""
    header = [str(c) for c in frame.columns]
    numeric_header = all(_is_number(c) for c in header)
    if numeric_header:
        report.fail('Feature order', 'The CSV has no header row. Feature rows must name every feature so that their order can be verified.')
    meta = [c for c in header if c not in features]
    missing = [f for f in features if f not in header]
    if missing:
        report.fail('Sensor dimensions', f'{len(missing)} of {len(features)} registered features are missing (first: {", ".join(missing[:4])}).')
    report.check('Sensor dimensions', True, f'All {len(features)} registered features are present.')
    if meta:
        report.warnings.append(f'{len(meta)} extra column(s) ignored: {", ".join(meta[:6])}{" ..." if len(meta) > 6 else ""}.')
    ordered = [c for c in header if c in features] == list(features)
    report.check('Feature order', True, 'Columns are in the registered order.' if ordered else 'Columns were matched by name and reordered to the registered order.')
    if not ordered:
        report.warnings.append('Feature columns were not in the registered order; they were matched by name.')
    if len(frame) > MAX_BATCH_ROWS:
        report.fail('Row count', f'{len(frame)} rows uploaded; the batch limit is {MAX_BATCH_ROWS}.')
    values = _numeric(frame[features], report, 'Feature rows')
    labels = [f'row {i + 1}' for i in range(len(values))]
    report.preprocessing = 'Feature vector passed unchanged to the model pipeline (its own imputer and scaler are inside the saved bundle).'
    return [dict(zip(features, row)) for row in values], labels


def _is_number(text: str) -> bool:
    try:
        return math.isfinite(float(text))
    except ValueError:
        return False


def parse_ur3_raw(frame: pd.DataFrame, features: list[str], report: ValidationReport) -> tuple[list[dict], list, pd.DataFrame]:
    from additional_datasets import ur3_cobotops as ur3
    missing = [s for s in ur3.SIGNALS if s not in frame.columns]
    if missing:
        report.fail('Sensor dimensions', f'Raw UR3 rows need columns {", ".join(ur3.SIGNALS)}; missing {", ".join(missing)}.')
    report.check('Sensor dimensions', True, f'{len(frame)} raw rows x 13 UR3 signals.')
    report.check('Feature order', True, 'Signals matched by name.')
    values = _numeric(frame[ur3.SIGNALS], report, 'UR3 raw rows')
    raw = pd.DataFrame(values, columns=ur3.SIGNALS)
    table, names = ur3.extract_features(raw)
    if list(names) != list(features):
        report.fail('Feature schema', 'Features computed by additional_datasets.ur3_cobotops do not match the saved model schema.')
    report.check('Feature schema', True, 'Rolling features computed with the Phase 8A UR3 preprocessing (window of 10 rows, no future rows).')
    if len(raw) < ur3.WINDOW:
        report.warnings.append(f'Only {len(raw)} rows: the first {ur3.WINDOW - 1} rows of a recording have shorter rolling windows than in training.')
    if len(table) > MAX_BATCH_ROWS:
        report.warnings.append(f'Only the last {MAX_BATCH_ROWS} rows are scored.')
        table = table.tail(MAX_BATCH_ROWS)
    report.preprocessing = 'additional_datasets.ur3_cobotops.extract_features'
    return [dict(zip(features, r)) for r in table[features].to_numpy()], [f'raw row {i + 1}' for i in table.index], raw


def parse_kuka_raw(frame: pd.DataFrame, features: list[str], report: ValidationReport) -> tuple[list[dict], list, pd.DataFrame]:
    from additional_datasets import kuka_collisions as kuka
    joints = [f'joint{j}' for j in kuka.JOINTS]
    cols = [c for c in joints if c in frame.columns]
    if len(cols) != 7:
        report.fail('Sensor dimensions', f'A raw KUKA window needs columns {", ".join(joints)}.')
    if len(frame) != kuka.WINDOW_SAMPLES:
        report.fail('Sensor dimensions', f'A raw KUKA window must have exactly {kuka.WINDOW_SAMPLES} rows; received {len(frame)}.')
    report.check('Sensor dimensions', True, '1024 samples x 7 joint torques.')
    report.check('Feature order', True, 'Joints matched by name (joint1..joint7).')
    values = _numeric(frame[joints], report, 'KUKA window')
    vector = np.concatenate([kuka.window_features(values[:, j]) for j in range(7)])
    if kuka.feature_names() != list(features):
        report.fail('Feature schema', 'Features computed by additional_datasets.kuka_collisions do not match the saved model schema.')
    report.check('Feature schema', True, 'Window statistics computed with the Phase 8A KUKA preprocessing.')
    report.preprocessing = 'additional_datasets.kuka_collisions.window_features'
    return [dict(zip(features, vector.astype(float)))], ['window'], pd.DataFrame(values, columns=joints)


RAW_PARSERS = {'additional_dataset_01': parse_ur3_raw, 'additional_dataset_03': parse_kuka_raw}


def detect_raw(dataset_id: str, frame: pd.DataFrame) -> bool:
    if dataset_id == 'additional_dataset_01':
        from additional_datasets import ur3_cobotops as ur3
        return set(ur3.SIGNALS) <= set(frame.columns) and not any(c.endswith('_roll_mean') for c in frame.columns)
    if dataset_id == 'additional_dataset_03':
        return {'joint1', 'joint7'} <= set(frame.columns) and 'joint1_mean' not in frame.columns
    return False


def prepare_upload(dataset_id: str, task: str, platform: str | None, name: str, payload: bytes, features: list[str]) -> PreparedInput:
    """Validate an uploaded CSV and turn it into observations for exactly one registered task."""
    report = ValidationReport(dataset_id, task, 'CSV upload')
    check_identity(report, dataset_id, task, platform)
    if dataset_id == reg.UCI:
        frame = _read_uci_headerless(name, payload, report)
        matrix = parse_uci(frame, report)
        return PreparedInput(dataset_id, task, [matrix], ['window'], report, platform, pd.DataFrame(matrix, columns=UCI_CHANNELS))
    frame = read_csv_upload(name, payload, report)
    if dataset_id == reg.HANDOVER:
        observation = parse_handover(frame, report)
        preview = pd.DataFrame(observation['wrench'], columns=UCI_CHANNELS).assign(timestamp_s=observation['timestamps'])
        return PreparedInput(dataset_id, task, [observation], ['recording'], report, platform, preview)
    if detect_raw(dataset_id, frame):
        rows, labels, preview = RAW_PARSERS[dataset_id](frame, features, report)
        return PreparedInput(dataset_id, task, rows, labels, report, platform, preview)
    rows, labels = parse_feature_rows(frame, features, report)
    return PreparedInput(dataset_id, task, rows, labels, report, platform)


def prepare_manual(dataset_id: str, task: str, platform: str | None, values, features: list[str] | None = None) -> PreparedInput:
    """Validate values typed into the manual-entry editor."""
    report = ValidationReport(dataset_id, task, 'Manual entry')
    check_identity(report, dataset_id, task, platform)
    if dataset_id == reg.UCI:
        frame = values if isinstance(values, pd.DataFrame) else pd.DataFrame(values, columns=UCI_CHANNELS)
        matrix = parse_uci(frame, report)
        return PreparedInput(dataset_id, task, [matrix], ['window'], report, platform, pd.DataFrame(matrix, columns=UCI_CHANNELS))
    if dataset_id == reg.HANDOVER:
        report.fail('Input method', 'Manual entry is not appropriate for Handover recordings (thousands of time-stamped wrench samples). Upload a CSV or choose a demonstration trial.')
    frame = values if isinstance(values, pd.DataFrame) else pd.DataFrame([values])
    rows, labels = parse_feature_rows(frame, list(features), report)
    report.preprocessing = 'Feature vector passed unchanged to the model pipeline.'
    return PreparedInput(dataset_id, task, rows, labels, report, platform)


def prepare_record(dataset_id: str, task: str, platform: str | None, observation, label: str, source: str, features: list[str] | None = None) -> PreparedInput:
    """A stored demonstration or permitted record. It is still validated like any other input."""
    report = ValidationReport(dataset_id, task, source)
    check_identity(report, dataset_id, task, platform)
    if dataset_id == reg.UCI:
        matrix = parse_uci(np.asarray(observation, dtype=np.float64), report)
        report.check('Feature order', True, 'Stored record in the documented channel order.')
        report.check('Missing values', True, 'No missing values.')
        return PreparedInput(dataset_id, task, [matrix], [label], report, platform, pd.DataFrame(matrix, columns=UCI_CHANNELS))
    if dataset_id == reg.HANDOVER:
        frame = pd.DataFrame(observation['wrench'], columns=UCI_CHANNELS)
        frame.insert(0, 'timestamp_s', observation['timestamps'])
        parsed = parse_handover(frame, report)
        return PreparedInput(dataset_id, task, [parsed], [label], report, platform, frame)
    frame = pd.DataFrame([observation])
    rows, _ = parse_feature_rows(frame, list(features or observation), report)
    report.preprocessing = 'Stored Phase 8A feature vector (built by the dataset module) passed unchanged to the model pipeline.'
    return PreparedInput(dataset_id, task, rows, [label], report, platform)
