"""Software-only robot health monitoring engine for UCI LP1-LP5 sensor windows."""
from health_monitoring.prediction_engine import RobotHealthEngine
from health_monitoring.robot_health import HealthReport, format_report

__all__ = ['RobotHealthEngine', 'HealthReport', 'format_report', 'UnifiedHealthInterface']


def __getattr__(name):
    # Imported on demand so the UCI engine does not depend on the Handover package at import time.
    if name == 'UnifiedHealthInterface':
        from health_monitoring.unified_interface import UnifiedHealthInterface
        return UnifiedHealthInterface
    raise AttributeError(name)
