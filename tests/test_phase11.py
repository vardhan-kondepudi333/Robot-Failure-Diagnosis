"""Phase 11 tests: new experiments, calibrators, anomaly percentiles, replay page and dashboard integration.

They also re-check that nothing frozen changed: served model files and locked Phase 5-8A result files.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
A = ROOT / 'reports' / 'phase11_artifacts'
CAL = ROOT / 'models' / 'saved' / 'phase11' / 'calibration.json'
REF = ROOT / 'models' / 'saved' / 'phase11' / 'anomaly_reference.json'
PAGE_SRC = "import sys, importlib\nsys.path.insert(0, {root!r})\nfrom dashboard import styles\nimportlib.import_module('dashboard.pages.{name}').render()\n"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_served_models_still_match_registry():
    reg = json.loads((ROOT / 'data' / 'metadata' / 'dataset_registry.json').read_text())
    checked = 0
    for d in reg['datasets'].values():
        for t in d['supported_tasks'].values():
            if t.get('model_path') and t.get('model_sha256'):
                assert sha(ROOT / t['model_path']) == t['model_sha256'], t['model_path']; checked += 1
    manifest = json.loads((ROOT / 'models' / 'saved' / 'phase7' / 'frozen_manifest.json').read_text())
    assert sha(ROOT / 'models' / 'saved' / 'phase7' / 'handover_models.joblib') == manifest['bundle_sha256']
    assert checked >= 11


def test_locked_headline_results_unchanged():
    t = pd.read_csv(ROOT / 'reports' / 'phase7_artifacts' / 'test_metrics.csv').set_index('evaluation')
    assert round(t.loc['main_all_robots', 'macro_f1'], 3) == 0.487 and int(t.loc['main_all_robots', 'n']) == 148
    m = pd.read_csv(ROOT / 'reports' / 'phase8a_artifacts' / 'model_results.csv').set_index('task')
    assert round(m.loc['failure_diagnosis_unseen_settings', 'test_macro_f1'], 3) == 0.300


def test_adaptation_results_are_complete_and_sane():
    s = pd.read_csv(A / 'expA_handover_adaptation_summary.csv')
    assert set(s.direction) == {'HSR_to_Kinova', 'Kinova_to_HSR'}
    assert set(s.method) == {'target_only', 'pooled', 'pooled_target_norm', 'coral'}
    assert ((s.ci95_low <= s.test_macro_f1_mean) & (s.test_macro_f1_mean <= s.ci95_high)).all()
    assert s.test_macro_f1_mean.between(0, 1).all()


def test_rocket_comparison_uses_same_records_as_phase5():
    s = pd.read_csv(A / 'expB_uci_rocket_summary.csv')
    assert set(s.task) == {'LP1', 'LP2', 'LP3', 'LP4', 'LP5'}
    n5 = pd.read_csv(ROOT / 'reports' / 'phase5_artifacts' / 'nested_cv_summary.csv').set_index('task')
    for _, r in s.iterrows():
        assert r.records == n5.loc[r.task, 'records']
        assert abs(r.phase5_nested_macro_f1 - n5.loc[r.task, 'pooled_f1_macro']) < 1e-9


def test_calibration_never_changes_the_predicted_class():
    c = pd.read_csv(A / 'expC_calibration_conformal.csv')
    assert c.top1_unchanged_by_calibration.all()
    assert (c.temperature > 0).all() and c.test_coverage.between(0, 1).all()
    cal = json.loads(CAL.read_text())['models']
    assert set(cal) == set(c.model)


def test_temperature_scaling_preserves_argmax():
    from dashboard.services.uncertainty_service import temper
    rng = np.random.default_rng(0)
    for _ in range(50):
        p = rng.dirichlet(np.ones(4))
        for t in (0.3, 1.0, 2.5):
            q = temper(p, t)
            assert q.argmax() == p.argmax() and abs(q.sum() - 1) < 1e-9


def test_anomaly_percentile_is_monotonic_and_bounded():
    from dashboard.services.uncertainty_service import anomaly_percentile
    ref = json.loads(REF.read_text())['detectors']
    for k, v in ref.items():
        d, t = k.split(':')
        q = np.asarray(v['quantiles'])
        scores = np.linspace(q[0] - 1, q[-1] + 1, 50)
        pcts = [anomaly_percentile(d, t, s)['percentile'] for s in scores]
        assert pcts[0] == 0 and pcts[-1] == 100 and all(np.diff(pcts) >= 0)


def test_threshold_sits_near_95th_reference_percentile():
    d = pd.read_csv(A / 'expD_anomaly_percentile.csv')
    assert d.threshold_percentile.between(90, 100).all()  # UCI LP2 threshold sits at the top of its 100 OOF normal scores


def test_replay_offers_only_validation_cycles():
    from dashboard.pages.recorded_replay import validation_cycles
    assert set(validation_cycles().partition) == {'val'}


def test_replay_event_metrics_exist_for_val_and_test():
    e = pd.read_csv(A / 'expE_ur3_replay_event_metrics.csv')
    assert set(e.partition) == {'val', 'test'} and set(e.task) == {'grip_lost', 'protective_stop', 'abnormal_state'}
    assert e.event_recall.between(0, 1).all() and (e.false_alarms_per_hour >= 0).all()


def _demo(dataset_id, task, index=0):
    from dashboard.services import data_service as ds, model_service as ms, prediction_service as ps, registry_service as reg, validation_service as vs
    features = ms.feature_names(dataset_id, task)
    row = ds.demo_records(dataset_id, task).iloc[index]
    platform = row['robot'] if dataset_id == reg.HANDOVER else reg.dataset(dataset_id).platforms[0]
    obs = ds.observation(dataset_id, task, row['record_id'], features)
    prepared = vs.prepare_record(dataset_id, task, platform, obs, str(row['record_id']), 'Demonstration sample', features)
    if dataset_id == reg.HANDOVER:
        prepared.observations = [ps.with_handover_task(o, 'R2H' if row['task'] == 'robot to human handover' else 'H2R') for o in prepared.observations]
    return prepared


@pytest.mark.parametrize('dataset_id,task', [('additional_dataset_03', 'contact_classification'), ('additional_dataset_01', 'grip_lost'),
                                             ('additional_dataset_04', 'screw_failure_diagnosis'), ('handover_failure_detection', 'outcome_classification')])
def test_prediction_records_carry_uncertainty_without_changing_the_prediction(dataset_id, task):
    from dashboard.services import prediction_service as ps
    rec = ps.run(_demo(dataset_id, task))[0]
    u = rec['uncertainty']
    assert u['status'] in ('SINGLE CLASS', 'AMBIGUOUS', 'NO CLASS'), u
    assert 0 < u['calibrated_confidence'] <= 1
    if u['status'] == 'SINGLE CLASS':
        assert [str(c) for c in u['prediction_set']] == [str(rec['predicted_category'])]


def test_uci_records_have_percentile_but_no_calibration():
    from dashboard.services import prediction_service as ps
    rec = ps.run(_demo('uci_robot_execution_failures', 'LP1'))[0]
    assert rec['uncertainty'] is None
    assert 0 <= rec['anomaly']['percentile']['percentile'] <= 100


def test_fewshot_voraus_k0_reproduces_frozen_result():
    v = pd.read_csv(A / 'expF_voraus_fewshot_summary.csv').set_index('k_per_class')
    m = pd.read_csv(ROOT / 'reports' / 'phase8a_artifacts' / 'model_results.csv').set_index('task')
    assert abs(v.loc[0, 'macro_f1_mean'] - m.loc['failure_diagnosis_unseen_settings', 'test_macro_f1']) < 1e-9
    assert v.macro_f1_mean.is_monotonic_increasing


def test_fewshot_me_ad_frozen_rows_match_phase8a():
    g = pd.read_csv(A / 'expG_me_ad_fewshot.csv')
    a = pd.read_csv(ROOT / 'reports' / 'phase8a_artifacts' / 'anomaly_results.csv')
    a = a[a.saved_primary_model.astype(bool) & (a.dataset_id == 'additional_dataset_05')].set_index('task')
    base = g[(g.method == 'frozen') & (g.k_new_normal_cycles == 0)].set_index('task')
    for task, r in base.iterrows():
        assert abs(r.roc_auc - a.loc[task, 'roc_auc']) < 1e-6, task


def test_hypothesis_family_is_complete_and_holm_is_valid():
    h = pd.read_csv(ROOT / 'reports' / 'phase12_artifacts' / 'hypothesis_tests.csv')
    assert len(h) == 27 and h.test_id.is_unique
    assert (h.p_holm >= h.p_bootstrap - 1e-12).all() and h.p_holm.between(0, 1).all()
    order = h.sort_values('p_bootstrap')
    assert order.p_holm.is_monotonic_increasing                          # Holm adjusted p-values are monotone in raw p
    assert ((h.ci95_low <= h.estimate_a_minus_b + 1e-9) & (h.estimate_a_minus_b <= h.ci95_high + 1e-9)).all()


def test_paper_tables_match_result_files():
    tex = (ROOT / 'paper' / 'tables' / 'tests.tex').read_text(encoding='utf-8')
    h = pd.read_csv(ROOT / 'reports' / 'phase12_artifacts' / 'hypothesis_tests.csv')
    for _, r in h.iterrows():
        assert f"{r.p_holm:.4f}" in tex and f"{r.estimate_a_minus_b:+.3f}" in tex
    cal = (ROOT / 'paper' / 'tables' / 'calibration.tex').read_text(encoding='utf-8')
    c = pd.read_csv(A / 'expC_calibration_conformal.csv')
    assert all(f"{v:.3f}" in cal for v in c.ece_calibrated)


def test_model_and_dataset_cards_cover_registry():
    reg = json.loads((ROOT / 'data' / 'metadata' / 'dataset_registry.json').read_text())['datasets']
    mc = (ROOT / 'docs' / 'MODEL_CARDS.md').read_text(encoding='utf-8'); dc = (ROOT / 'docs' / 'DATASET_CARDS.md').read_text(encoding='utf-8')
    for did, d in reg.items():
        assert d['dataset_name'] in dc
        for task in d['supported_tasks']:
            assert f"{d['dataset_name']}: {task}" in mc


@pytest.mark.parametrize('name', ['recorded_replay', 'research_extensions'])
def test_new_pages_render_without_exception(name):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_string(PAGE_SRC.format(root=str(ROOT), name=name), default_timeout=180).run()
    assert not at.exception, [e.message for e in at.exception]
