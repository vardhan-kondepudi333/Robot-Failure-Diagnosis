"""Session-only prediction history. Nothing is written to disk and no personal data is stored."""
from __future__ import annotations

import pandas as pd

from dashboard.services.prediction_service import history_row

KEY = 'rhm_history'


def _store(state) -> list:
    if KEY not in state:
        state[KEY] = []
    return state[KEY]


def add(state, records: list[dict]) -> None:
    _store(state).extend(records)


def records(state) -> list[dict]:
    return list(_store(state))


def count(state) -> int:
    return len(_store(state))


def get(state, prediction_id: str) -> dict | None:
    return next((r for r in _store(state) if r['prediction_id'] == prediction_id), None)


def clear(state) -> None:
    state[KEY] = []


def frame(state, datasets=None, platforms=None) -> pd.DataFrame:
    rows = [history_row(r) for r in _store(state)]
    table = pd.DataFrame(rows)
    if table.empty:
        return pd.DataFrame(columns=['timestamp', 'prediction_id', 'dataset', 'robot_platform', 'task', 'model', 'input_method', 'input', 'input_validation', 'status',
                                     'predicted_category', 'confidence', 'anomaly_result', 'anomaly_score', 'anomaly_threshold', 'severity_index', 'severity_status'])
    if datasets:
        table = table[table.dataset.isin(datasets)]
    if platforms:
        table = table[table.robot_platform.isin(platforms)]
    return table.reset_index(drop=True)


def to_csv(table: pd.DataFrame) -> bytes:
    return table.to_csv(index=False).encode('utf-8')
