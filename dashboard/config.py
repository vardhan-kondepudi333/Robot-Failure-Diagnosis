"""Central settings for the Phase 8B dashboard."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / 'dashboard'
REPORTS = ROOT / 'reports'
DEMO_DATA = DASHBOARD / 'demo_data'
REGISTRY_PATH = ROOT / 'data' / 'metadata' / 'dataset_registry.json'
MODEL_MANIFEST_PATH = ROOT / 'data' / 'metadata' / 'model_manifest.json'

APP_NAME = 'INTELLIGENT ROBOT HEALTH MONITORING SYSTEM'
APP_SUBTITLE = 'Multi-Dataset Machine Learning-Based Robot Failure Diagnosis and Anomaly Monitoring'
PROJECT_NAME = 'Intelligent Robot Health Monitoring and Failure Prognosis Using Machine Learning'
PHASE = 'Phase 13'

SCOPE_STATEMENT = ('This software analyses recorded robot sensor data. It is not connected to a live robot, '
                   'does not stream telemetry and does not predict future failures or remaining useful life.')

# Upload limits. The Streamlit server limit is also set in .streamlit/config.toml.
MAX_UPLOAD_MB = float(os.environ.get('RHM_MAX_UPLOAD_MB', '25'))
MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)
MAX_BATCH_ROWS = int(os.environ.get('RHM_MAX_BATCH_ROWS', '500'))
MAX_RAW_ROWS = int(os.environ.get('RHM_MAX_RAW_ROWS', '200000'))

# Status vocabulary used everywhere (Phase 7 of the brief).
NORMAL, ABNORMAL, WARNING = 'NORMAL', 'ABNORMAL', 'WARNING'
UNSUPPORTED_INPUT, MODEL_UNAVAILABLE, NOT_EVALUATED = 'UNSUPPORTED INPUT', 'MODEL UNAVAILABLE', 'NOT EVALUATED'
NOT_AVAILABLE = 'NOT AVAILABLE'
STATUS_LABELS = (NORMAL, ABNORMAL, WARNING, UNSUPPORTED_INPUT, MODEL_UNAVAILABLE, NOT_EVALUATED)

# Design tokens (dark industrial theme).
COLORS = {
    'bg': '#0E1117', 'panel': '#161B22', 'panel_alt': '#1C2330', 'border': '#2A3343', 'text': '#E6EDF3', 'muted': '#8B98A9',
    'accent': '#F5A524', 'accent_2': '#3FA7D6',
    NORMAL: '#2EB67D', ABNORMAL: '#E5484D', WARNING: '#F5A524', UNSUPPORTED_INPUT: '#A970FF',
    MODEL_UNAVAILABLE: '#6E7781', NOT_EVALUATED: '#6E7781', NOT_AVAILABLE: '#6E7781',
}
SERIES = ['#3FA7D6', '#F5A524', '#2EB67D', '#E5484D', '#A970FF', '#59C3C3', '#F78C6B', '#C3E88D', '#FF79C6', '#8B98A9']
