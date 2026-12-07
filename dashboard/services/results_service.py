"""Read saved evaluation results. Every number shown on the research pages comes from these files.

Nothing is recomputed from test data here; the files were written by Phases 5, 7 and 8A.
"""
from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd

from dashboard.config import REPORTS
from dashboard.services import registry_service as reg

P5, P7, P8 = REPORTS / 'phase5_artifacts', REPORTS / 'phase7_artifacts', REPORTS / 'phase8a_artifacts'


@lru_cache(maxsize=64)
def csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def _read(path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f'Result file is missing: {path.relative_to(REPORTS.parent)}')
    return csv(str(path))


# --- Phase 8A -------------------------------------------------------------------------------
def p8_classification() -> pd.DataFrame:
    return _read(P8 / 'model_results.csv')


def p8_anomaly() -> pd.DataFrame:
    table = _read(P8 / 'anomaly_results.csv')
    extra = P8 / 'anomaly_extra_metrics.csv'
    if extra.exists():
        table = table.merge(csv(str(extra)), on=['dataset_id', 'task', 'detector'], how='left')
    return table


def p8_confusion(dataset_id: str, task: str) -> pd.DataFrame | None:
    path = P8 / f'confusion_{dataset_id}_{task}.csv'
    return pd.read_csv(path, index_col=0) if path.exists() else None


def p8_signal_importance() -> pd.DataFrame:
    return _read(P8 / 'explain_signal_importance.csv')


def p8_model_importance() -> pd.DataFrame:
    return _read(P8 / 'explain_model_importance.csv')


def p8_class_importance() -> pd.DataFrame:
    return _read(P8 / 'explain_class_importance.csv')


def p8_cross_dataset() -> pd.DataFrame:
    return _read(P8 / 'cross_dataset_experiments.csv')


def p8_channel_shift() -> pd.DataFrame:
    return _read(P8 / 'cross_dataset_channel_shift.csv')


def p8_domain_separability() -> dict:
    path = P8 / 'cross_dataset_domain_separability.json'
    return json.loads(path.read_text()) if path.exists() else {}


def me_ad_diagnostics() -> pd.DataFrame:
    return _read(P8 / 'me_ad_diagnostics.csv')


def me_ad_trend() -> pd.DataFrame:
    return _read(P8 / 'me_ad_degradation_trend.csv')


def detector_validation(dataset_id: str, task: str) -> dict:
    """Test-set rates of the saved detector, as reported by Phase 5 or Phase 8A."""
    if dataset_id == reg.UCI:
        table = _read(REPORTS / 'validated_anomaly_results.csv')
        row = table[(table.task == task) & table.prespecified_deployment_config.astype(bool)]
        if row.empty:
            return {}
        r = row.iloc[0]
        return {'detector': r.method, 'evaluation': 'Phase 5 repeated grouped cross-validation (out-of-fold)', 'false_positive_rate': r.false_positive_rate,
                'false_negative_rate': r.false_negative_rate, 'precision': r.precision, 'recall': r.recall, 'f1': r.f1, 'roc_auc': r.roc_auc_mean_of_folds,
                'threshold_policy': r.threshold_policy, 'normal_records': r.normal_records, 'failure_records': r.failure_records}
    table = p8_anomaly()
    row = table[(table.dataset_id == dataset_id) & (table.task == task) & table.saved_primary_model.astype(bool)]
    if row.empty:
        return {}
    r = row.iloc[0]
    return {'detector': r.detector, 'evaluation': 'Phase 8A one-time test evaluation', 'false_positive_rate': r.false_positive_rate, 'false_negative_rate': r.false_negative_rate,
            'precision': r.precision, 'recall': r.recall, 'f1': r.f1, 'roc_auc': r.roc_auc, 'pr_auc': r.get('pr_auc'), 'threshold_policy': r.threshold_policy,
            'train_normal_rows': r.train_normal_rows, 'val_normal_rows': r.val_normal_rows, 'test_rows': r.test_rows}


# --- Phase 7 -------------------------------------------------------------------------------
def p7_metrics() -> pd.DataFrame:
    return _read(P7 / 'test_metrics.csv')


def p7_confusion() -> pd.DataFrame:
    return pd.read_csv(P7 / 'test_confusion_matrix.csv', index_col=0)


def p7_per_class() -> pd.DataFrame:
    return _read(P7 / 'test_per_class.csv')


def p7_subgroups() -> pd.DataFrame:
    return _read(P7 / 'test_subgroups.csv')


def p7_cross_robot() -> pd.DataFrame:
    return _read(P7 / 'cross_robot_differences.csv')


def p7_signal_importance() -> pd.DataFrame:
    return _read(P7 / 'validation_signal_importance.csv')


# --- Phase 5 -------------------------------------------------------------------------------
def p5_nested_summary() -> pd.DataFrame:
    return _read(P5 / 'nested_cv_summary.csv')


def p5_selected_models() -> pd.DataFrame:
    return _read(P5 / 'final_selected_models.csv')


def p5_confusion(task: str) -> pd.DataFrame | None:
    path = P5 / f'nested_confusion_{task}.csv'
    return pd.read_csv(path, index_col=0) if path.exists() else None


def p5_feature_importance(task: str) -> pd.DataFrame:
    return _read(P5 / 'explainability' / f'{task.lower()}_feature_importance.csv')


def p5_class_comparison(task: str) -> pd.DataFrame:
    return _read(P5 / 'explainability' / f'{task.lower()}_class_feature_comparison.csv')


def p5_explainability_status() -> pd.DataFrame:
    return _read(P5 / 'explainability' / 'explainability_status.csv')


def p5_class_recall() -> pd.DataFrame:
    return _read(P5 / 'nested_class_recall.csv')


def p5_anomaly() -> pd.DataFrame:
    table = _read(REPORTS / 'validated_anomaly_results.csv')
    return table[table.prespecified_deployment_config.astype(bool)]


def p5_severity_records() -> pd.DataFrame:
    return _read(P5 / 'severity_records.csv')
