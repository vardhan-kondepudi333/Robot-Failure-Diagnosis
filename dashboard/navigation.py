"""Page registry for st.navigation."""
from __future__ import annotations

from dashboard.pages import (anomaly_detection, cross_robot_analysis, dataset_explorer, dataset_selection, evidence, explainability, failure_prediction, health_monitoring,
                             model_performance, overview, prediction_history, recorded_replay, research_extensions, sensor_visualisation,
                             severity_assessment)

SECTIONS = {
    'Monitoring': [
        (overview.render, 'System Overview', ':material/dashboard:', 'overview'),
        (dataset_selection.render, 'Dataset & Robot Selection', ':material/precision_manufacturing:', 'selection'),
        (failure_prediction.render, 'Failure Classification', ':material/troubleshoot:', 'classification'),
        (health_monitoring.render, 'Health Monitoring', ':material/monitor_heart:', 'health'),
        (anomaly_detection.render, 'Anomaly Detection', ':material/crisis_alert:', 'anomaly'),
        (severity_assessment.render, 'Severity Assessment', ':material/speed:', 'severity'),
        (recorded_replay.render, 'Recorded Replay', ':material/replay:', 'replay'),
    ],
    'Research': [
        (explainability.render, 'Explainable AI', ':material/insights:', 'explainability'),
        (model_performance.render, 'Model Performance', ':material/leaderboard:', 'performance'),
        (cross_robot_analysis.render, 'Cross-Robot Analysis', ':material/compare_arrows:', 'cross-robot'),
        (research_extensions.render, 'Research Extensions', ':material/science:', 'extensions'),
        (evidence.render, 'Evidence & Model Cards', ':material/fact_check:', 'evidence'),
    ],
    'Data': [
        (dataset_explorer.render, 'Dataset Explorer', ':material/dataset:', 'datasets'),
        (sensor_visualisation.render, 'Sensor Visualisation', ':material/show_chart:', 'sensors'),
        (prediction_history.render, 'Prediction History', ':material/history:', 'history'),
    ],
}

PAGE_COUNT = sum(len(v) for v in SECTIONS.values())


def build(st) -> dict:
    return {section: [st.Page(fn, title=title, icon=icon, url_path=path, default=(path == 'overview')) for fn, title, icon, path in items] for section, items in SECTIONS.items()}
