"""Overlap-aware grouping of UCI Robot Execution Failures records.

Exact SHA-256 grouping only catches byte-identical 15x6 records. The raw files also
contain records that are time-shifted windows of one another, or the same rows in a
different order. Those records carry shared sensor samples, so placing them on both
sides of a split leaks information even though their hashes differ.

Two records are linked when any of these holds:
  * identical sensor hash,
  * identical multiset of 6-channel rows (row-reordered copy),
  * at least ``min_shared_rows`` identical 6-channel rows,
  * a contiguous run of at least ``min_run`` identical rows at any time lag.

Groups are the connected components of that graph, built over all five LP files so
one physical observation keeps one group identity across LP tasks.
"""
from __future__ import annotations

import collections
import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN_SHARED_ROWS = 3
MIN_RUN = 3


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def longest_common_run(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
    """Longest contiguous run of identical rows between two windows, at any lag.

    Returns ``(run_length, lag)`` where ``lag`` is ``index_in_b - index_in_a``.
    """
    equal = (a[:, None, :] == b[None, :, :]).all(axis=2)
    run = np.zeros((equal.shape[0] + 1, equal.shape[1] + 1), dtype=int)
    best, lag = 0, 0
    for i, j in zip(*np.nonzero(equal)):
        run[i + 1, j + 1] = run[i, j] + 1
        if run[i + 1, j + 1] > best:
            best, lag = int(run[i + 1, j + 1]), int(j - i)
    return best, lag


def shared_row_count(a: np.ndarray, b: np.ndarray) -> int:
    """Number of 6-channel rows common to both windows, counting multiplicity."""
    ca = collections.Counter(map(tuple, a.tolist()))
    cb = collections.Counter(map(tuple, b.tolist()))
    return sum((ca & cb).values())


@dataclass
class GroupingResult:
    records: pd.DataFrame
    edges: pd.DataFrame


def build_overlap_groups(
    matrices: np.ndarray,
    hashes: list[str],
    record_ids: list[str],
    labels: list[str],
    min_shared_rows: int = MIN_SHARED_ROWS,
    min_run: int = MIN_RUN,
) -> GroupingResult:
    """Build connected-component groups over a pooled set of records."""
    n = len(matrices)
    uf = _UnionFind(n)
    edges = []

    by_hash = collections.defaultdict(list)
    for i, h in enumerate(hashes):
        by_hash[h].append(i)
    for members in by_hash.values():
        for other in members[1:]:
            uf.union(members[0], other)

    by_row = collections.defaultdict(set)
    for i, m in enumerate(matrices):
        for row in map(tuple, m.tolist()):
            by_row[row].add(i)

    candidates = set()
    for members in by_row.values():
        if len(members) > 1:
            candidates.update(itertools.combinations(sorted(members), 2))

    for i, j in sorted(candidates):
        if hashes[i] == hashes[j]:
            continue
        shared = shared_row_count(matrices[i], matrices[j])
        run, lag = longest_common_run(matrices[i], matrices[j])
        permuted = shared == matrices[i].shape[0]
        linked = permuted or shared >= min_shared_rows or run >= min_run
        if linked:
            uf.union(i, j)
            reason = 'row_reordered_copy' if permuted else (
                'time_shifted_overlap' if run >= min_run else 'shared_rows')
            edges.append({
                'record_a': record_ids[i], 'record_b': record_ids[j],
                'label_a': labels[i], 'label_b': labels[j],
                'shared_rows': shared, 'longest_run': run, 'lag': lag,
                'reason': reason, 'labels_differ': labels[i] != labels[j],
            })

    roots = [uf.find(i) for i in range(n)]
    order = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    records = pd.DataFrame({
        'record_id': record_ids,
        'sensor_hash': hashes,
        'label': labels,
        'overlap_group': [f'OG_{order[r]:03d}' for r in roots],
    })
    columns = ['record_a', 'record_b', 'label_a', 'label_b', 'shared_rows',
               'longest_run', 'lag', 'reason', 'labels_differ']
    return GroupingResult(records=records, edges=pd.DataFrame(edges, columns=columns))
