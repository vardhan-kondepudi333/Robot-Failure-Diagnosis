"""Report structure and text rendering for the robot health engine."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

SCOPE_NOTE = ('Diagnoses a post-failure-detection sensor window. It does not predict future failures, '
              'remaining useful life or physical damage.')


@dataclass
class HealthReport:
    task: str | None
    data_validation_status: str
    execution_status: str
    predicted_failure_category: str | None = None
    prediction_confidence: float | None = None
    confidence_type: str | None = None
    validated_class_recall: float | None = None
    anomaly_status: str | None = None
    anomaly_score: float | None = None
    anomaly_threshold: float | None = None
    abnormality_severity_index: float | None = None
    severity_reference_percentile: float | None = None
    severity_description: str | None = None
    important_features: list = field(default_factory=list)
    important_sensor_channels: list = field(default_factory=list)
    model_identifier: str | None = None
    warnings: list = field(default_factory=list)
    error: str | None = None
    recommendation: str = ''
    robot_metadata: dict = field(default_factory=dict)
    scope_note: str = SCOPE_NOTE

    def to_dict(self) -> dict:
        return asdict(self)


def format_report(report: HealthReport) -> str:
    """Render a report as plain text."""
    lines = ['ROBOT HEALTH MONITOR', f'Task: {report.task or "UNKNOWN"}', f'Data Validation: {report.data_validation_status}']
    if report.error:
        return '\n'.join(lines + [f'Execution Status: {report.execution_status}', f'Error: {report.error}'])
    lines += [
        f'Execution Status: {report.execution_status}',
        f'Predicted Failure Category: {report.predicted_failure_category}',
        f'Prediction Confidence: {report.prediction_confidence:.3f} ({report.confidence_type})',
        f'Nested-CV Recall For This Category: {report.validated_class_recall:.3f}',
        f'Anomaly Status: {report.anomaly_status} (score {report.anomaly_score:.4f}, threshold {report.anomaly_threshold:.4f})',
        f'Experimental Abnormality Severity Index: {report.abnormality_severity_index:.3f} '
        f'({report.severity_reference_percentile:.0f}th percentile of normal reference; {report.severity_description})',
        'Important Sensor Features:',
    ]
    lines += [f'  * {f["feature"]} (effect {f["effect_on_predicted_class_score"]:+.3f})' for f in report.important_features]
    lines += [f'Sensor Channels Involved: {", ".join(report.important_sensor_channels) or "none identified"}',
              f'Model Identifier: {report.model_identifier}']
    lines += [f'Warning: {w}' for w in report.warnings]
    lines += ['Recommendation:', f'  {report.recommendation}', f'Scope: {report.scope_note}']
    return '\n'.join(lines)
