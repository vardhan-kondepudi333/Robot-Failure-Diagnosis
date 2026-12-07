import re

import pandas as pd
import pytest

from preprocessing.phase5_dataset import ROOT, TASKS

REPORTS = ROOT / 'reports'
REQUIRED = ['independent_validation_audit.md', 'nested_cv_results.csv', 'validated_anomaly_results.csv', 'severity_reanalysis.md',
            'feature_formula_audit.md', 'final_model_recommendations.md', 'phase5_project_audit.md', 'independent_validation_results.md',
            'leakage_audit.md', 'final_model_comparison.csv', 'final_model_selection.md', 'handover_dataset_readiness.md',
            'final_system_architecture.md', 'phase5_completion_summary.md']
ORIGINALS = ['baseline_model_results.md', 'anomaly_detection_results.md', 'severity_estimation_feasibility.md', 'model_comparison.csv',
             'cross_validation_results.csv', 'handover_preprocessing_readiness.md']


def read(name):
    return (REPORTS / name).read_text(encoding='utf-8')


@pytest.mark.parametrize('name', REQUIRED)
def test_required_report_exists_and_is_not_empty(name):
    assert (REPORTS / name).stat().st_size > 200


@pytest.mark.parametrize('name', ORIGINALS)
def test_original_reports_are_preserved_unchanged(name):
    assert (REPORTS / name).read_bytes() == (ROOT / 'backups' / 'pre_phase5_20261118' / 'reports' / name).read_bytes()


@pytest.mark.parametrize('name', ['independent_validation_results.md', 'phase5_completion_summary.md', 'final_model_recommendations.md'])
def test_reported_macro_f1_matches_result_file(name):
    text = read(name)
    summary = pd.read_csv(REPORTS / 'phase5_artifacts' / 'nested_cv_summary.csv')
    for row in summary.itertuples():
        line = next(l for l in text.splitlines() if l.startswith(f'| {row.task} |'))
        assert f'{row.pooled_f1_macro:.3f}' in line


def test_every_task_has_an_unbiased_comparison_row():
    comparison = pd.read_csv(REPORTS / 'final_model_comparison.csv')
    assert set(comparison[comparison.row_type == 'unbiased_auto_selection'].task) == set(TASKS)


def test_severity_report_withdraws_the_monotonic_claim():
    text = read('severity_reanalysis.md')
    assert 'claim of strictly monotonic scaling across LP3 categories is withdrawn' in text
    assert 'Experimental Abnormality Severity Index' in text


def test_handover_report_states_training_is_blocked():
    text = read('handover_dataset_readiness.md')
    assert 'Supervised training is blocked' in text and 'has not been demonstrated' in text


def test_summary_does_not_claim_prognosis_capabilities():
    text = read('phase5_completion_summary.md').lower()
    assert 'remaining useful life cannot be estimated' in text
    assert 'diagnoses failures and does not predict them' in text
    assert not re.search(r'(?<!not )(predicts|forecasts) (future )?failures', text)


def test_overnight_summary_keeps_original_text_below_notice():
    text = read('overnight_execution_summary.md')
    original = (ROOT / 'backups' / 'pre_phase5_20261118' / 'reports' / 'overnight_execution_summary.md').read_text(encoding='utf-8')
    assert text.startswith('# Corrected Results Notice') and text.endswith(original)
