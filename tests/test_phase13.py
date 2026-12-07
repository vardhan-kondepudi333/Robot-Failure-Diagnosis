"""Phase 13 tests: new feature families (H), ensembles (I), robustness stress test (J), the Phase 13 test family
and the Evidence & Model Cards page. They also re-check that frozen models and earlier result files are unchanged.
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
P13 = ROOT / 'reports' / 'phase13_artifacts'
P8 = ROOT / 'reports' / 'phase8a_artifacts'


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_frozen_phase8a_models_unchanged():
    m = pd.read_csv(P8 / 'model_results.csv')
    for r in m.itertuples():
        assert sha(ROOT / r.model_path) == r.model_sha256, r.model_path


def test_phase12_family_untouched():
    t = pd.read_csv(ROOT / 'reports' / 'phase12_artifacts' / 'hypothesis_tests.csv')
    assert len(t) == 27 and int(t['significant_holm_0.05'].sum()) == 11


# ---- H: feature families -------------------------------------------------------------------------
def test_new_feature_families_shapes_and_ranges():
    from phase13.feature_families import FAMILIES, extract, family_names, feature_sets
    rng = np.random.default_rng(0); m = rng.normal(0, 50, (20, 15, 6)); m[0] = 0.0  # include an all-zero window
    for f in FAMILIES:
        x = extract(m, f)
        assert x.shape == (20, len(family_names(f))) and np.isfinite(x).all(), f
    sp = extract(m, 'spectral_30').reshape(20, 6, 5)
    assert np.allclose(sp[1:, :, :3].sum(2), 1.0) and np.allclose(sp[0], 0.0)   # band fractions sum to 1; zero window -> zeros
    assert (sp[:, :, 4] >= -1e-12).all() and (sp[:, :, 4] <= 1 + 1e-12).all()      # normalised entropy in [0, 1]
    assert (np.abs(extract(m, 'coupling_15')) <= 1 + 1e-9).all()
    sh = extract(m, 'shape_18').reshape(20, 6, 3)
    assert ((sh[:, :, 0] >= 0) & (sh[:, :, 0] <= 1)).all() and ((sh[:, :, 2] >= 0) & (sh[:, :, 2] <= 1)).all()
    sets = feature_sets(m)
    assert sets['extended_203'].shape[1] == 203 and np.array_equal(sets['base_122'], sets['extended_203'][:, :122])


def test_feature_family_names_do_not_claim_physical_units():
    from phase13.feature_families import FAMILIES, family_names
    names = ' '.join(n for f in FAMILIES for n in family_names(f)).lower()
    for word in ('jerk', 'newton', 'energy_j', 'joule', 'power'):
        assert word not in names


def test_expH_summary_complete():
    s = pd.read_csv(P13 / 'expH_feature_family_summary.csv')
    assert len(s) == 5 * 2 * 6 and set(s.algorithm) == {'RF', 'HGB'}
    assert np.allclose(s[s.feature_set == 'base_122'].difference_vs_base, 0)
    assert s.pooled_macro_f1_mean.between(0, 1).all()
    n5 = pd.read_csv(ROOT / 'reports' / 'phase11_artifacts' / 'expB_uci_rocket_summary.csv').groupby('task').phase5_nested_macro_f1.first()
    assert np.allclose(s.phase5_nested_macro_f1, s.task.map(n5))      # reference copied, not recomputed


# ---- I: ensembles --------------------------------------------------------------------------------
def test_expI_reproduces_served_validation_and_test_scores():
    s = pd.read_csv(P13 / 'expI_ensemble_summary.csv'); m = pd.read_csv(P8 / 'model_results.csv').set_index(['dataset_id', 'task'])
    assert len(s) == 6
    for r in s.itertuples():
        assert r.served_val_macro_f1 == pytest.approx(m.loc[(r.dataset_id, r.task), 'val_macro_f1'], abs=1e-9)
        assert r.served_test_macro_f1 == pytest.approx(m.loc[(r.dataset_id, r.task), 'test_macro_f1'], abs=1e-9)
        assert r.members.count(' + ') == 2 and 'SVM_RBF' not in r.members


# ---- J: robustness -------------------------------------------------------------------------------
def test_expJ_clean_level_matches_locked_test_score():
    nz = pd.read_csv(P13 / 'expJ_noise_robustness.csv'); m = pd.read_csv(P8 / 'model_results.csv').set_index(['dataset_id', 'task'])
    clean = nz[nz.level == 0]
    assert len(clean) == 6
    for r in clean.itertuples():
        assert r.macro_f1_mean == pytest.approx(m.loc[(r.dataset_id, r.task), 'test_macro_f1'], abs=1e-9)
    assert set(nz.level) == {0.0, 0.1, 0.25, 0.5, 1.0}
    ls = pd.read_csv(P13 / 'expJ_sensor_loss.csv')
    assert (ls.features_removed > 0).all() and ls.groupby(['dataset_id', 'task']).size().min() >= 2


def test_signal_grouping():
    from phase13.robustness import signal_of
    assert signal_of('Current_J0_roll_std') == 'Current_J0' and signal_of('joint3_diff_peak') == 'joint3'
    assert signal_of('actual_TCP_force_2_rms') == 'actual_TCP_force_2'


# ---- Phase 13 hypothesis family ------------------------------------------------------------------
def test_phase13_holm_family_valid():
    t = pd.read_csv(P13 / 'hypothesis_tests_phase13.csv')
    assert len(t) == 16 and t.test_id.is_unique
    assert (t.p_holm >= t.p_bootstrap - 1e-12).all() and t.p_holm.le(1).all()
    assert ((t.ci95_low <= t.estimate_a_minus_b + 1e-9) & (t.estimate_a_minus_b <= t.ci95_high + 1e-9)).all()
    assert (t['significant_holm_0.05'] == (t.p_holm < 0.05)).all()


# ---- dashboard ------------------------------------------------------------------------------------
def test_evidence_page_registered():
    from dashboard.navigation import SECTIONS
    paths = [p for items in SECTIONS.values() for *_, p in items]
    assert 'evidence' in paths and len(paths) == len(set(paths))


def test_evidence_page_renders():
    from streamlit.testing.v1 import AppTest
    src = ("import sys\nsys.path.insert(0, {root!r})\nfrom dashboard.pages import evidence\nevidence.render()\n").format(root=str(ROOT))
    at = AppTest.from_string(src, default_timeout=60).run()
    assert not at.exception
    assert any('Evidence' in m.value for m in at.markdown)
