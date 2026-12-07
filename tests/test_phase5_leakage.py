import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.leakage_audit import audit_folds, linked_pairs
from evaluation.nested_cross_validation import grouped_splits
from preprocessing.grouping import build_overlap_groups, longest_common_run, shared_row_count
from preprocessing.phase5_dataset import RAW_DIR, ROOT, TASKS, load_task
from preprocessing.uci_loader import load_all_uci

TASK_LIST = list(TASKS)


def window(seed):
    return np.random.default_rng(seed).integers(-500, 500, size=(15, 6))


def grouped(matrices):
    ids = [f'R{i}' for i in range(len(matrices))]
    hashes = [hashlib.sha256(m.tobytes()).hexdigest() for m in matrices]
    return build_overlap_groups(np.array(matrices), hashes, ids, ['x'] * len(matrices)).records.overlap_group.tolist()


def test_longest_common_run_finds_time_shift():
    a = window(1)
    b = np.vstack([a[4:], window(2)[:4]])
    assert longest_common_run(a, b) == (11, -4)
    assert shared_row_count(a, b) == 11


def test_time_shifted_windows_share_a_group():
    a = window(1)
    groups = grouped([a, np.vstack([a[5:], window(2)[:5]]), window(3)])
    assert groups[0] == groups[1] != groups[2]


def test_row_reordered_copy_shares_a_group():
    a = window(4)
    groups = grouped([a, a[np.random.default_rng(0).permutation(15)], window(5)])
    assert groups[0] == groups[1] != groups[2]


def test_exact_duplicates_share_a_group():
    a = window(6)
    groups = grouped([a, a.copy(), window(7)])
    assert groups[0] == groups[1] != groups[2]


def test_grouping_links_transitively():
    a = window(8)
    b = np.vstack([a[6:], window(9)[:6]])
    c = np.vstack([b[6:], window(10)[:6]])
    groups = grouped([a, b, c])
    assert groups[0] == groups[1] == groups[2]


@pytest.mark.parametrize('task', TASK_LIST)
def test_exact_duplicates_never_split_across_groups(task):
    data = load_task(task)
    table = pd.DataFrame({'h': data.hashes, 'g': data.overlap_groups})
    assert table.groupby('h').g.nunique().max() == 1


@pytest.mark.parametrize('task', TASK_LIST)
def test_no_exact_conflicting_labels_remain(task):
    data = load_task(task)
    table = pd.DataFrame({'h': data.hashes, 'y': data.labels})
    assert table.groupby('h').y.nunique().max() == 1


def test_quarantined_lp5_conflict_was_not_reintroduced():
    with open(ROOT / 'data' / 'quarantine' / 'quarantine_records.csv', newline='') as f:
        records = list(csv.DictReader(f))
    assert {r['record_id'] for r in records} == {'LP5_044', 'LP5_045'}
    data = load_task('LP5')
    assert not {r['sensor_hash'] for r in records} & set(data.hashes)
    assert not {'LP5_044', 'LP5_045'} & set(data.record_ids)
    assert len(data.labels) == 162


def test_lp2_and_lp3_contain_identical_sensor_records_in_order():
    raw = load_all_uci(str(RAW_DIR))
    assert np.array_equal(raw['LP2']['matrices'], raw['LP3']['matrices'])


def test_lp4_sequences_are_all_inside_lp5():
    raw = load_all_uci(str(RAW_DIR))
    assert set(raw['LP4']['hashes']) <= set(raw['LP5']['hashes'])


def test_shared_sequences_keep_one_group_across_tasks():
    lookup = {}
    for task in TASK_LIST:
        data = load_task(task)
        for h, g in zip(data.hashes, data.overlap_groups):
            assert lookup.setdefault(h, g) == g


@pytest.mark.parametrize('task', TASK_LIST)
def test_every_outer_and_inner_fold_is_leak_free(task, monkeypatch):
    import evaluation.leakage_audit as audit
    monkeypatch.setattr(audit, 'TASKS', (task,))
    folds = audit_folds('overlap', repeats=5)
    assert len(folds) == 5 * (5 + 5 * 3)
    for column in ('record_overlap', 'overlap_group_intersection', 'sensor_hash_intersection', 'linked_pairs_crossing_split'):
        assert folds[column].sum() == 0, column


def test_hash_only_grouping_would_leak_overlapping_windows():
    data = load_task('LP4')
    pairs = linked_pairs(data)
    crossing = 0
    for train, test in grouped_splits(data.labels, data.hash_groups, 5, 42):
        train_set, test_set = set(train.tolist()), set(test.tolist())
        crossing += sum((a in train_set and b in test_set) or (b in train_set and a in test_set) for a, b in pairs)
    assert crossing > 0


def test_saved_fold_audit_is_clean_for_corrected_grouping():
    audit = pd.read_csv(ROOT / 'reports' / 'phase5_artifacts' / 'fold_integrity_audit.csv')
    corrected = audit[audit.grouping == 'overlap']
    assert len(corrected) == 500
    assert corrected.linked_pairs_crossing_split.sum() == 0


def test_grouped_splits_cover_every_record_once():
    data = load_task('LP1')
    tests = np.concatenate([test for _, test in grouped_splits(data.labels, data.overlap_groups, 5, 42)])
    assert sorted(tests.tolist()) == list(range(len(data.labels)))
