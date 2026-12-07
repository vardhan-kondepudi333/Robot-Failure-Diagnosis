"""Automated duplicate, overlap, label-conflict and fold-separation audit.

Run:  python -m evaluation.leakage_audit
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from evaluation.nested_cross_validation import INNER_SPLITS, OUTER_SPLITS, grouped_splits
from feature_engineering.corrected_features import extract_features
from models.model_selection import REPRESENTATIONS
from preprocessing.grouping import longest_common_run, shared_row_count
from preprocessing.phase5_dataset import RAW_DIR, ROOT, TASKS, TaskData, global_grouping, load_task
from preprocessing.uci_loader import load_all_uci

ARTIFACTS = ROOT / 'reports' / 'phase5_artifacts'
REPEATS = 5


def linked_pairs(data: TaskData) -> list[tuple[int, int]]:
    """Index pairs in this task that are linked by duplication or sensor overlap."""
    position = {r: i for i, r in enumerate(data.record_ids.tolist())}
    pairs = set()
    edges = global_grouping().edges
    for a, b in zip(edges.record_a, edges.record_b):
        if a in position and b in position:
            pairs.add(tuple(sorted((position[a], position[b]))))
    for _, idx in pd.Series(range(len(data.hashes))).groupby(data.hashes):
        pairs.update(itertools.combinations(sorted(idx.tolist()), 2))
    return sorted(pairs)


def fold_violations(data: TaskData, train, test, pairs) -> dict:
    train_set, test_set = set(train.tolist()), set(test.tolist())
    crossing = sum(1 for a, b in pairs if (a in train_set and b in test_set) or (b in train_set and a in test_set))
    return {
        'train_records': len(train), 'test_records': len(test),
        'record_overlap': len(train_set & test_set),
        'overlap_group_intersection': len(set(data.overlap_groups[train]) & set(data.overlap_groups[test])),
        'sensor_hash_intersection': len(set(data.hashes[train]) & set(data.hashes[test])),
        'linked_pairs_crossing_split': crossing,
    }


def audit_folds(grouping: str, repeats: int = REPEATS, seed: int = 42) -> pd.DataFrame:
    rows = []
    for task in TASKS:
        data = load_task(task); pairs = linked_pairs(data); groups = data.groups(grouping)
        for repeat in range(repeats):
            for fold, (train, test) in enumerate(grouped_splits(data.labels, groups, OUTER_SPLITS, seed + repeat)):
                rows.append({'task': task, 'grouping': grouping, 'repeat': repeat, 'level': 'outer', 'outer_fold': fold, 'inner_fold': -1,
                             **fold_violations(data, train, test, pairs)})
                inner = grouped_splits(data.labels[train], groups[train], INNER_SPLITS, seed + 1000 * repeat + fold)
                for k, (a, b) in enumerate(inner):
                    rows.append({'task': task, 'grouping': grouping, 'repeat': repeat, 'level': 'inner', 'outer_fold': fold, 'inner_fold': k,
                                 **fold_violations(data, train[a], train[b], pairs)})
    return pd.DataFrame(rows)


def duplicate_feature_vectors() -> pd.DataFrame:
    rows = []
    for task in TASKS:
        data = load_task(task)
        for representation in REPRESENTATIONS:
            X = pd.DataFrame(np.round(extract_features(data.matrices, representation), 9))
            keys = X.apply(lambda r: hash(tuple(r)), axis=1)
            frame = pd.DataFrame({'key': keys, 'group': data.overlap_groups, 'label': data.labels})
            repeated = frame[frame.duplicated('key', keep=False)]
            summary = repeated.groupby('key').agg(groups=('group', 'nunique'), labels=('label', 'nunique'))
            rows.append({'task': task, 'representation': representation, 'records_in_duplicate_vectors': len(repeated),
                         'duplicate_vector_sets': len(summary), 'sets_spanning_multiple_groups': int((summary.groups > 1).sum()),
                         'sets_with_conflicting_labels': int((summary.labels > 1).sum())})
    return pd.DataFrame(rows)


def cross_task_relationships() -> pd.DataFrame:
    raw = load_all_uci(str(RAW_DIR))
    rows = []
    for a, b in itertools.combinations(TASKS, 2):
        sa, sb = set(raw[a]['hashes']), set(raw[b]['hashes'])
        rows.append({'task_a': a, 'task_b': b, 'records_a': raw[a]['n_records'], 'records_b': raw[b]['n_records'],
                     'unique_sequences_a': len(sa), 'unique_sequences_b': len(sb), 'shared_unique_sequences': len(sa & sb),
                     'all_a_sequences_in_b': sa <= sb, 'all_b_sequences_in_a': sb <= sa,
                     'identical_record_order': raw[a]['hashes'] == raw[b]['hashes']})
    return pd.DataFrame(rows)


def label_mapping(a: str, b: str) -> pd.DataFrame:
    raw = load_all_uci(str(RAW_DIR))
    to_b = pd.DataFrame({'h': raw[b]['hashes'], 'label_b': raw[b]['labels']}).groupby('h').label_b.agg(lambda s: ' | '.join(sorted(set(s))))
    frame = pd.DataFrame({'h': raw[a]['hashes'], 'label_a': raw[a]['labels']})
    frame['label_b'] = frame.h.map(to_b).fillna('(sequence absent)')
    out = frame.groupby(['label_a', 'label_b']).size().rename('records').reset_index()
    out.insert(0, 'mapping', f'{a} to {b}')
    return out


def conflict_checks() -> pd.DataFrame:
    rows = []
    raw = load_all_uci(str(RAW_DIR))
    for task in TASKS:
        data = load_task(task)
        table = pd.DataFrame({'h': data.hashes, 'g': data.overlap_groups, 'y': data.labels})
        raw_table = pd.DataFrame({'h': raw[task]['hashes'], 'y': raw[task]['labels']})
        quarantined = raw[task]['n_records'] - len(data.labels)
        rows.append({'task': task, 'raw_records': raw[task]['n_records'], 'clean_records': len(data.labels), 'quarantined_records': quarantined,
                     'raw_exact_conflict_sequences': int((raw_table.groupby('h').y.nunique() > 1).sum()),
                     'clean_exact_conflict_sequences': int((table.groupby('h').y.nunique() > 1).sum()),
                     'exact_hash_groups': table.h.nunique(), 'overlap_groups': table.g.nunique(),
                     'overlap_groups_with_mixed_labels': int((table.groupby('g').y.nunique() > 1).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    global_grouping().edges.to_csv(ARTIFACTS / 'overlap_edges.csv', index=False)
    global_grouping().records.to_csv(ARTIFACTS / 'overlap_group_assignments.csv', index=False)
    corrected, legacy = audit_folds('overlap'), audit_folds('hash')
    pd.concat([corrected, legacy]).to_csv(ARTIFACTS / 'fold_integrity_audit.csv', index=False)
    duplicate_feature_vectors().to_csv(ARTIFACTS / 'duplicate_feature_vectors.csv', index=False)
    cross_task_relationships().to_csv(ARTIFACTS / 'cross_task_relationships.csv', index=False)
    pd.concat([label_mapping('LP2', 'LP3'), label_mapping('LP4', 'LP5'), label_mapping('LP2', 'LP5')]).to_csv(ARTIFACTS / 'cross_task_label_mapping.csv', index=False)
    conflict_checks().to_csv(ARTIFACTS / 'conflict_checks.csv', index=False)
    for name, frame in (('overlap', corrected), ('hash', legacy)):
        print(name, 'splits audited', len(frame), 'splits with crossing linked pairs', int((frame.linked_pairs_crossing_split > 0).sum()),
              'total crossing pairs', int(frame.linked_pairs_crossing_split.sum()))


if __name__ == '__main__':
    main()
