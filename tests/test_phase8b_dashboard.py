"""Phase 8B dashboard tests: startup, registry routing, inputs, predictions, exports and error handling."""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dashboard import config as C
from dashboard.components import charts, report_generator
from dashboard.services import data_service as ds, history_service as hs, model_service as ms, prediction_service as ps, registry_service as reg, results_service as rs, validation_service as vs

ROOT = Path(__file__).resolve().parents[1]
PAGES = ['overview', 'dataset_selection', 'failure_prediction', 'health_monitoring', 'anomaly_detection', 'severity_assessment', 'explainability', 'model_performance',
         'cross_robot_analysis', 'dataset_explorer', 'sensor_visualisation', 'prediction_history']
PAGE_SRC = "import sys, importlib\nsys.path.insert(0, {root!r})\nfrom dashboard import styles\nimportlib.import_module('dashboard.pages.{name}').render()\n"


def _demo(dataset_id, task, index=0):
    features = ms.feature_names(dataset_id, task)
    row = ds.demo_records(dataset_id, task).iloc[index]
    platform = row['robot'] if dataset_id == reg.HANDOVER else reg.dataset(dataset_id).platforms[0]
    obs = ds.observation(dataset_id, task, row['record_id'], features)
    prepared = vs.prepare_record(dataset_id, task, platform, obs, str(row['record_id']), 'Demonstration sample', features)
    if dataset_id == reg.HANDOVER:
        prepared.observations = [ps.with_handover_task(o, 'R2H' if row['task'] == 'robot to human handover' else 'H2R') for o in prepared.observations]
    return prepared, row


def _csv(frame: pd.DataFrame, header=True) -> bytes:
    return frame.to_csv(index=False, header=header).encode()


# 1. Dashboard startup --------------------------------------------------------------------------
def test_app_starts_and_builds_twelve_pages():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / 'dashboard' / 'app.py'), default_timeout=120).run()
    assert not at.exception, [e.message for e in at.exception]
    from dashboard.navigation import PAGE_COUNT
    assert PAGE_COUNT == 15  # Phase 11 added Recorded Replay and Research Extensions; Phase 13 added Evidence & Model Cards


@pytest.mark.parametrize('name', PAGES)
def test_every_page_renders_without_exception(name):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_string(PAGE_SRC.format(root=str(ROOT), name=name), default_timeout=120).run()
    assert not at.exception, [e.message for e in at.exception]


# 2. Dataset registry loading -----------------------------------------------------------------
def test_registry_lists_only_integrated_datasets():
    raw = json.loads((ROOT / 'data' / 'metadata' / 'dataset_registry.json').read_text())
    integrated = {k for k, v in raw['datasets'].items() if v['status'] == 'INTEGRATED'}
    assert {d.dataset_id for d in reg.datasets()} == integrated
    assert len(integrated) == 7
    s = reg.summary()
    assert s['datasets'] == 7 and s['tasks'] == 17 and s['classification_models'] == 11 and s['registry_detectors'] == 6


def test_unserved_models_are_not_offered():
    tasks = {(t.dataset_id, t.task) for t in reg.all_tasks()}
    assert ('additional_dataset_02', 'failure_diagnosis_known_settings') not in tasks
    for n in (2, 4, 5, 6):
        assert ('additional_dataset_05', f'official_task_{n}') not in tasks


# 3-4. Dataset and robot platform selection ---------------------------------------------------
def test_platforms_come_from_registry():
    assert reg.dataset(reg.HANDOVER).platforms == ['Toyota HSR', 'Kinova Gen3']
    assert len(reg.named_platforms()) == 7


def test_wrong_platform_is_rejected():
    report = vs.ValidationReport('additional_dataset_03', 'contact_classification', 'test')
    with pytest.raises(vs.InputRejected, match='does not match'):
        vs.check_identity(report, 'additional_dataset_03', 'contact_classification', 'Universal Robots UR3')


def test_unknown_dataset_and_task_are_rejected():
    with pytest.raises(vs.InputRejected):
        vs.check_identity(vs.ValidationReport('x', None, 't'), 'not_a_dataset', None, None)
    with pytest.raises(vs.InputRejected, match='not supported'):
        vs.check_identity(vs.ValidationReport('additional_dataset_03', 'grip_lost', 't'), 'additional_dataset_03', 'grip_lost', None)


# 5. Model loading ------------------------------------------------------------------------------
@pytest.mark.parametrize('info', reg.all_tasks(), ids=lambda t: f'{t.dataset_id}:{t.task}')
def test_every_registered_model_passes_integrity_and_loads(info):
    assert ms.model_status(info.dataset_id, info.task)['status'] == ms.AVAILABLE
    assert ms.load_bundle(info.dataset_id, info.task) is not None


def test_integrity_failure_blocks_model(monkeypatch):
    original = reg.task

    def tampered(dataset_id, task):
        info = original(dataset_id, task)
        info.model_sha256 = '0' * 64
        return info
    monkeypatch.setattr(reg, 'task', tampered)
    status = ms.model_status('additional_dataset_03', 'contact_classification')
    assert status['status'] == ms.INTEGRITY_FAILED
    with pytest.raises(RuntimeError):
        ms.load_bundle('additional_dataset_03', 'contact_classification')


def test_missing_model_gives_model_unavailable(monkeypatch):
    prepared, _ = _demo('additional_dataset_03', 'contact_classification')
    monkeypatch.setattr(ms, 'model_status', lambda d, t: {'status': ms.MISSING, 'message': 'Registered model file is missing: x'})
    record = ps.run(prepared)[0]
    assert record['health_status'] == C.MODEL_UNAVAILABLE and record['predicted_category'] is None


# 6. Correct preprocessing routing ----------------------------------------------------------------
def test_feature_schemas_are_dataset_specific():
    assert len(ms.feature_names('additional_dataset_01', 'grip_lost')) == 39
    assert len(ms.feature_names('additional_dataset_02', 'anomaly_detection')) == 650
    assert len(ms.feature_names('additional_dataset_03', 'contact_classification')) == 56
    assert len(ms.feature_names('additional_dataset_04', 'screw_failure_diagnosis')) == 105
    assert len(ms.feature_names('additional_dataset_05', 'official_task_1')) == 48


def test_features_of_one_dataset_are_rejected_by_another():
    prepared, _ = _demo('additional_dataset_03', 'contact_classification')
    frame = pd.DataFrame(prepared.observations)
    with pytest.raises(vs.InputRejected, match='missing'):
        vs.prepare_upload('additional_dataset_04', 'screw_failure_diagnosis', None, 'k.csv', _csv(frame), ms.feature_names('additional_dataset_04', 'screw_failure_diagnosis'))


def test_validation_scores_reproduce_through_dashboard_path():
    from sklearn.metrics import f1_score
    reported = rs.p8_classification().set_index(['dataset_id', 'task'])
    for d, t in [('additional_dataset_03', 'contact_classification'), ('additional_dataset_04', 'screw_failure_diagnosis')]:
        rows = ds.permitted_rows(d, t)
        val = rows[rows.partition == 'val']
        bundle = ms.load_bundle(d, t)
        pred = bundle['pipeline'].predict(val[bundle['features']].to_numpy(dtype=np.float32))
        assert f1_score(val[ds.LABEL_COLUMN[(d, t)]].astype(str), pred.astype(str), average='macro') == pytest.approx(reported.loc[(d, t), 'val_macro_f1'], abs=1e-9)


def test_kuka_raw_window_uses_kuka_preprocessing():
    from additional_datasets import kuka_collisions as kuka
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(1024, 7)), columns=[f'joint{j}' for j in range(1, 8)])
    prepared = vs.prepare_upload('additional_dataset_03', 'contact_classification', None, 'w.csv', _csv(frame), kuka.feature_names())
    assert prepared.report.preprocessing.startswith('additional_datasets.kuka_collisions')
    expected = np.concatenate([kuka.window_features(frame.to_numpy()[:, j]) for j in range(7)])
    assert np.allclose(list(prepared.observations[0].values()), expected, atol=1e-5)


def test_ur3_raw_rows_use_ur3_preprocessing():
    from additional_datasets import ur3_cobotops as ur3
    frame = ds.cached_signals('additional_dataset_01')[ur3.SIGNALS].head(30)
    features = ms.feature_names('additional_dataset_01', 'grip_lost')
    prepared = vs.prepare_upload('additional_dataset_01', 'grip_lost', None, 'r.csv', _csv(frame), features)
    assert prepared.report.preprocessing == 'additional_datasets.ur3_cobotops.extract_features' and len(prepared.observations) == 30


# 7. CSV upload -------------------------------------------------------------------------------------
def test_uci_csv_upload_with_and_without_header():
    matrix = ds.observation(reg.UCI, 'LP1', ds.records(reg.UCI, 'LP1').record_id.iloc[0])
    frame = pd.DataFrame(matrix, columns=list(vs.UCI_CHANNELS))
    for payload in (_csv(frame), _csv(frame, header=False)):
        prepared = vs.prepare_upload(reg.UCI, 'LP1', None, 'w.csv', payload, [])
        assert np.allclose(prepared.observations[0], matrix)


def test_feature_csv_upload_batch():
    features = ms.feature_names('additional_dataset_04', 'screw_failure_diagnosis')
    rows = ds.permitted_rows('additional_dataset_04', 'screw_failure_diagnosis').head(5)
    prepared = vs.prepare_upload('additional_dataset_04', 'screw_failure_diagnosis', None, 'f.csv', _csv(rows[['sample', 'label'] + features]), features)
    assert len(prepared.observations) == 5 and prepared.report.warnings  # metadata columns are ignored with a warning
    records = ps.run(prepared)
    assert all(r['predicted_category'] in ('damaged_screw', 'extra_component', 'missing_screw', 'normal') for r in records)


def test_handover_csv_upload():
    frame = ds.handover_signal('trial0002')
    prepared = vs.prepare_upload(reg.HANDOVER, 'outcome_classification', 'Toyota HSR', 'h.csv', _csv(frame), ms.feature_names(reg.HANDOVER, 'outcome_classification'))
    prepared.observations = [ps.with_handover_task(o, 'R2H') for o in prepared.observations]
    record = ps.run(prepared)[0]
    assert record['predicted_category'] in ('success', 'no approach', 'no grasp', 'drop') and record['health_status'] in (C.NORMAL, C.ABNORMAL)


# 8. Manual input ------------------------------------------------------------------------------------
def test_manual_uci_entry():
    matrix = ds.observation(reg.UCI, 'LP4', ds.records(reg.UCI, 'LP4').record_id.iloc[3])
    prepared = vs.prepare_manual(reg.UCI, 'LP4', None, pd.DataFrame(matrix, columns=list(vs.UCI_CHANNELS)))
    assert prepared.report.status == vs.VALID


def test_manual_feature_entry_and_handover_refusal():
    features = ms.feature_names('additional_dataset_05', 'official_task_1')
    obs = ds.observation('additional_dataset_05', 'official_task_1', ds.records('additional_dataset_05', 'official_task_1').record_id.iloc[0], features)
    prepared = vs.prepare_manual('additional_dataset_05', 'official_task_1', None, pd.DataFrame([obs]), features)
    assert len(prepared.observations) == 1
    with pytest.raises(vs.InputRejected, match='not appropriate'):
        vs.prepare_manual(reg.HANDOVER, 'outcome_classification', 'Toyota HSR', {}, [])


# 9. Input validation ---------------------------------------------------------------------------------
def test_uci_wrong_dimensions_rejected():
    with pytest.raises(vs.InputRejected, match='15 rows'):
        vs.prepare_upload(reg.UCI, 'LP1', None, 'w.csv', _csv(pd.DataFrame(np.ones((14, 6)), columns=list(vs.UCI_CHANNELS))), [])


def test_missing_values_rejected():
    frame = pd.DataFrame(np.ones((15, 6)), columns=list(vs.UCI_CHANNELS))
    frame.iloc[3, 2] = np.nan
    with pytest.raises(vs.InputRejected, match='missing'):
        vs.prepare_upload(reg.UCI, 'LP1', None, 'w.csv', _csv(frame), [])


def test_non_numeric_rejected():
    frame = pd.DataFrame(np.ones((15, 6)), columns=list(vs.UCI_CHANNELS)).astype(object)
    frame.iloc[0, 0] = '=cmd|calc'
    with pytest.raises(vs.InputRejected, match='non-numeric'):
        vs.prepare_upload(reg.UCI, 'LP1', None, 'w.csv', _csv(frame), [])


def test_headerless_feature_rows_rejected_and_reordering_reported():
    features = ms.feature_names('additional_dataset_03', 'contact_classification')
    rows = ds.permitted_rows('additional_dataset_03', 'contact_classification').head(2)[features]
    with pytest.raises(vs.InputRejected, match='no header'):
        vs.prepare_upload('additional_dataset_03', 'contact_classification', None, 'f.csv', _csv(rows, header=False), features)
    shuffled = rows[features[::-1]]
    prepared = vs.prepare_upload('additional_dataset_03', 'contact_classification', None, 'f.csv', _csv(shuffled), features)
    assert any('order' in w for w in prepared.report.warnings)
    assert list(prepared.observations[0]) == features


def test_file_type_size_and_binary_checks(monkeypatch):
    with pytest.raises(vs.InputRejected, match='Unsupported file type'):
        vs.prepare_upload(reg.UCI, 'LP1', None, 'model.joblib', b'abc', [])
    with pytest.raises(vs.InputRejected, match='binary|UTF-8'):
        vs.prepare_upload(reg.UCI, 'LP1', None, 'w.csv', b'\x80\x00\x01\x02', [])
    monkeypatch.setattr(vs, 'MAX_UPLOAD_BYTES', 10)
    with pytest.raises(vs.InputRejected, match='limit'):
        vs.prepare_upload(reg.UCI, 'LP1', None, 'w.csv', b'Fx,Fy\n1,2\n3,4\n', [])


# 10. Failure classification -----------------------------------------------------------------------
@pytest.mark.parametrize('dataset_id,task', [(t.dataset_id, t.task) for t in reg.all_tasks() if t.task_type == 'classification'])
def test_classification_on_demo_samples(dataset_id, task):
    prepared, row = _demo(dataset_id, task)
    record = ps.run(prepared)[0]
    assert record['input_validation'] in (vs.VALID, vs.VALID_WARN)
    assert record['predicted_category'] is not None and 0.0 <= record['confidence'] <= 1.0
    assert record['health_status'] in (C.NORMAL, C.ABNORMAL, C.WARNING)
    assert record['important_features']


# 11. Anomaly detection ----------------------------------------------------------------------------
@pytest.mark.parametrize('dataset_id,task', [(t.dataset_id, t.task) for t in reg.all_tasks() if t.task_type == 'anomaly_detection'])
def test_anomaly_detection_on_demo_samples(dataset_id, task):
    prepared, _ = _demo(dataset_id, task)
    record = ps.run(prepared)[0]
    a = record['anomaly']
    assert a['is_anomaly'] == (a['score'] > a['threshold'])
    assert record['anomaly_status'] in (C.NORMAL, C.ABNORMAL) and record['predicted_category'] is None
    assert a['validation_fpr'] is not None


def test_uci_lp3_anomaly_is_not_evaluated():
    prepared, _ = _demo(reg.UCI, 'LP3')
    record = ps.run(prepared)[0]
    assert record['anomaly'] is None and record['anomaly_status'] == C.NOT_EVALUATED


# 12. Severity estimation -----------------------------------------------------------------------------
def test_severity_only_for_uci():
    from severity_estimation.severity_index import ExperimentalAbnormalitySeverityIndex
    prepared, _ = _demo(reg.UCI, 'LP1', 1)
    record = ps.run(prepared)[0]
    expected = float(ExperimentalAbnormalitySeverityIndex().score(prepared.observations[0])[0])
    assert record['severity_status'] == 'EXPERIMENTAL' and record['severity']['index'] == pytest.approx(expected)
    comp = record['severity']['components']
    assert comp['force_term'] + comp['squared_force_term'] + comp['torque_term'] == pytest.approx(expected)
    other = ps.run(_demo('additional_dataset_03', 'contact_classification')[0])[0]
    assert other['severity'] is None and other['severity_status'] == C.NOT_AVAILABLE


# 13. Explainability --------------------------------------------------------------------------------
def test_explainability_sources_exist():
    for task in ('LP1', 'LP2', 'LP3', 'LP4', 'LP5'):
        assert not rs.p5_feature_importance(task).empty
    assert not rs.p7_signal_importance().empty
    sig = rs.p8_signal_importance()
    assert {'additional_dataset_01', 'additional_dataset_02', 'additional_dataset_03', 'additional_dataset_04'} <= set(sig.dataset_id)


# 14. Model performance display -------------------------------------------------------------------
def test_preserved_headline_results():
    main = rs.p7_metrics().set_index('evaluation').loc['main_all_robots']
    assert round(main.macro_f1, 3) == 0.487 and main.accuracy == 0.5 and int(main.n) == 148
    v = rs.p8_classification().set_index(['dataset_id', 'task']).loc[('additional_dataset_02', 'failure_diagnosis_unseen_settings')]
    assert round(v.test_macro_f1, 3) == 0.300


def test_confusion_chart_builds():
    fig = charts.confusion(rs.p7_confusion(), 'x')
    assert fig.data[0].z.shape == (4, 4)


# 15. Cross-robot results display ------------------------------------------------------------------
def test_cross_robot_results_are_all_negative():
    diff = rs.p7_cross_robot()
    assert (diff.macro_f1_difference < 0).all() and (diff.ci95_high < 0).all()
    assert (rs.p8_cross_dataset().status.isin(['NOT SUPPORTED', 'COMPLETED'])).all()


# 16. Sensor plotting ----------------------------------------------------------------------------------
@pytest.mark.parametrize('dataset_id', [d.dataset_id for d in reg.datasets()])
def test_sensor_plot_for_each_dataset(dataset_id):
    samples = ds.signal_samples(dataset_id)
    assert samples
    frame, time_col, channels, _ = ds.signal_frame(dataset_id, samples[0]['sample_id'])
    assert not frame.empty and set(channels[:3]) <= set(frame.columns)
    fig = charts.time_series(frame, time_col, channels[:2], 't', 'x')
    assert len(fig.data) == 2


def test_cache_holds_no_test_partition():
    for folder in ('handover', 'ur3', 'kuka', 'voraus', 'aursad', 'me_ad'):
        index = json.loads((C.DEMO_DATA / folder / 'index.json').read_text())
        assert all('test' not in str(s['partition']) for s in index['samples']), folder


def test_demo_records_never_come_from_test():
    for t in reg.all_tasks():
        if t.dataset_id in (reg.UCI, reg.HANDOVER):
            continue
        assert set(ds.records(t.dataset_id, t.task).partition) <= {'train', 'val'}
    with pytest.raises(ds.HeldOutAccessError):
        test_row = ds.task_partitions('additional_dataset_03', 'contact_classification').query("partition == 'test'").iloc[0]
        ds.observation('additional_dataset_03', 'contact_classification', f"{test_row.label}_window_{test_row.window}", ms.feature_names('additional_dataset_03', 'contact_classification'))


# 17-18. Prediction history and CSV export ----------------------------------------------------------
def test_history_filter_and_csv_export():
    state = {}
    records = ps.run(_demo('additional_dataset_03', 'contact_classification')[0]) + ps.run(_demo(reg.UCI, 'LP1')[0])
    hs.add(state, records)
    assert hs.count(state) == 2
    assert len(hs.frame(state, datasets=['UCI Robot Execution Failures'])) == 1
    assert len(hs.frame(state, platforms=['KUKA LWR4+ 7-axis arm'])) == 1
    exported = pd.read_csv(io.BytesIO(hs.to_csv(hs.frame(state))))
    assert list(exported.columns[:5]) == ['timestamp', 'prediction_id', 'dataset', 'robot_platform', 'task'] and len(exported) == 2
    hs.clear(state)
    assert hs.count(state) == 0


# 19. Individual report generation -----------------------------------------------------------------
def test_individual_reports_have_thirteen_sections():
    record = ps.run(_demo(reg.UCI, 'LP1', 1)[0])[0]
    sections = report_generator.sections(record)
    assert [s[0].split('.')[0] for s in sections] == [str(i) for i in range(1, 15)]  # Phase 11 added item 14 (uncertainty)
    text = report_generator.to_text(record)
    assert 'not a measure of physical damage' in text and 'does not predict future failures' in text
    pdf = report_generator.to_pdf(record)
    assert pdf[:4] == b'%PDF'
    assert pd.read_csv(io.BytesIO(report_generator.to_csv(record))).shape[0] == 17  # 3 metadata rows + 14 items


# 20. Error handling ----------------------------------------------------------------------------------
def test_rejected_record_has_unsupported_input_status():
    report = vs.ValidationReport(reg.UCI, 'LP1', 'CSV upload')
    try:
        vs.prepare_upload(reg.UCI, 'LP1', None, 'w.csv', b'Fx\n1\n', [])
    except vs.InputRejected as exc:
        report = exc.report
    record = ps.rejected_record(reg.UCI, 'LP1', None, 'CSV upload', report)
    assert record['health_status'] == C.UNSUPPORTED_INPUT and record['predicted_category'] is None
    assert 'rejected' in report_generator.interpretation(record)


def test_prediction_failure_is_reported_not_substituted(monkeypatch):
    prepared, _ = _demo('additional_dataset_04', 'screw_failure_diagnosis')

    def boom(*a, **k):
        raise RuntimeError('simulated failure')
    monkeypatch.setattr(ps, '_run_registry', boom)
    record = ps.run(prepared)[0]
    assert record['health_status'] == C.MODEL_UNAVAILABLE and 'simulated failure' in record['status_reason'] and record['predicted_category'] is None


def test_model_version_mismatch_is_rejected():
    prepared, _ = _demo('additional_dataset_03', 'contact_classification')
    result = ms.interface().predict('additional_dataset_03', 'contact_classification', prepared.observations[0], model_id='additional_dataset_03:contact_classification:000000000000')
    assert result['prediction_status'] == 'REJECTED' and 'Unknown model' in result['message']


def test_frozen_files_unchanged_by_dashboard():
    manifest = json.loads((ROOT / 'models' / 'saved' / 'phase7' / 'frozen_manifest.json').read_text())
    assert ms.file_sha256(ROOT / 'models' / 'saved' / 'phase7' / 'handover_models.joblib') == manifest['bundle_sha256']
    for t in reg.all_tasks():
        if t.model_sha256:
            assert ms.file_sha256(ROOT / t.model_path) == t.model_sha256


# UI click-through flows (Streamlit AppTest) -------------------------------------------------------
def _page(name):
    from streamlit.testing.v1 import AppTest
    return AppTest.from_string(PAGE_SRC.format(root=str(ROOT), name=name), default_timeout=180)


@pytest.mark.parametrize('dataset_id,task', [('uci_robot_execution_failures', 'LP1'), ('handover_failure_detection', 'outcome_classification'), ('additional_dataset_02', 'failure_diagnosis_unseen_settings')])
def test_ui_failure_classification_run(dataset_id, task):
    at = _page('failure_prediction')
    at.session_state['rhm_selection'] = {'dataset_id': dataset_id, 'platform': reg.dataset(dataset_id).platforms[0], 'task': task, 'detector_task': None}
    at.run()
    at.button(key='fp_run').click().run()
    assert not at.exception, [e.message for e in at.exception]
    assert len(at.session_state['rhm_history']) == 1
    assert at.session_state['rhm_history'][0]['predicted_category'] is not None
    assert any(b.label.startswith('Download report') for b in at.get('download_button'))


def test_ui_health_monitoring_scores_companion_tasks():
    at = _page('health_monitoring')
    at.session_state['rhm_selection'] = {'dataset_id': 'additional_dataset_04', 'platform': 'Universal Robots UR3e with OnRobot Screwdriver', 'task': 'screw_failure_diagnosis', 'detector_task': None}
    at.run()
    at.button(key='hm_run').click().run()
    assert not at.exception, [e.message for e in at.exception]
    tasks = [r['task'] for r in at.session_state['rhm_history']]
    assert tasks == ['screw_failure_diagnosis', 'anomaly_detection']


def test_ui_anomaly_and_severity_and_history():
    at = _page('anomaly_detection').run()
    at.button(key='ad_run').click().run()
    assert not at.exception and at.session_state['rhm_history'][0]['anomaly'] is not None
    sv = _page('severity_assessment').run()
    sv.button(key='sv_run').click().run()
    assert not sv.exception and sv.session_state['sv_last']['severity_status'] == 'EXPERIMENTAL'
    ph = _page('prediction_history')
    ph.session_state['rhm_history'] = sv.session_state['rhm_history']
    ph.run()
    assert not ph.exception
    assert 'Export history to CSV' in [b.label for b in ph.get('download_button')]


def test_ui_rejected_upload_is_shown_not_predicted():
    at = _page('failure_prediction').run()
    at.radio(key='fp_method').set_value('B. Manual entry').run()
    assert not at.exception
    assert 'rhm_history' not in at.session_state or not at.session_state['rhm_history']
