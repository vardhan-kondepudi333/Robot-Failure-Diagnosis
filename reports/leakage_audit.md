# Leakage and Duplicate Audit

## Result

Exact-hash grouping, used by the original project, did not keep related records apart. 423 of 500 audited outer and inner splits placed linked records on both sides. The corrected overlap-aware grouping produced 0 such splits out of 500.

Correcting this did not lower measured performance. Nested macro F1 under the two groupings differs by amounts within fold-to-fold variation (see `reports/model_selection_bias_audit.csv`). The leak was a real design defect, but this audit found no evidence that it materially inflated the scores.

## Fold separation

| Grouping | Fold level | Splits audited | Splits with linked records across train and test | Linked pairs crossing the split |
|---|---|---|---|---|
| hash | inner | 375 | 313 | 1872 |
| hash | outer | 125 | 110 | 724 |
| overlap | inner | 375 | 0 | 0 |
| overlap | outer | 125 | 0 | 0 |

Each split was checked for shared records, overlap groups, sensor hashes and linked pairs. The record-level results are in `reports/phase5_artifacts/fold_integrity_audit.csv`.

## Overlap beyond exact duplicates

Records are linked when they share a sensor hash, the same rows in a different order, at least 3 identical 6-channel rows, or a contiguous run of at least 3 identical rows at any time lag.

| Link type | Within-task record pairs | Pairs with different labels |
|---|---|---|
| row_reordered_copy | 6 | 2 |
| shared_rows | 26 | 0 |
| time_shifted_overlap | 54 | 11 |

The link list is in `reports/phase5_artifacts/overlap_edges.csv`. Records that share sensor samples but carry different labels stay in the dataset and are held in one group, so they can never sit on both sides of a split. They remain a source of label noise.

## Duplicates and conflicting labels

| Task | Raw records | Clean records | Quarantined | Raw exact conflicts | Clean exact conflicts | Exact-hash groups | Overlap groups | Overlap groups with mixed labels |
|---|---|---|---|---|---|---|---|---|
| LP1 | 88 | 88 | 0 | 0 | 0 | 88 | 81 | 0 |
| LP2 | 47 | 47 | 0 | 0 | 0 | 46 | 43 | 1 |
| LP3 | 47 | 47 | 0 | 0 | 0 | 46 | 43 | 0 |
| LP4 | 117 | 117 | 0 | 0 | 0 | 116 | 93 | 3 |
| LP5 | 164 | 162 | 2 | 1 | 0 | 161 | 135 | 5 |

The two LP5 records with identical sensors and conflicting labels (`LP5_044`, `LP5_045`) remain quarantined and were not reintroduced.

Identical feature vectors spanning more than one group: 0. Identical feature vectors with conflicting labels: 0.

## Relationships between LP tasks

| Task A | Task B | Unique sequences A | Unique sequences B | Shared | All of A inside B | Same record order |
|---|---|---|---|---|---|---|
| LP2 | LP3 | 46 | 46 | 46 | Yes | Yes |
| LP2 | LP5 | 46 | 162 | 45 | No | No |
| LP3 | LP5 | 46 | 162 | 45 | No | No |
| LP4 | LP5 | 116 | 162 | 116 | Yes | No |

LP2 and LP3 hold the same sensor records in the same order with different targets. Every LP4 sequence appears in LP5. LP tasks are therefore modelled separately and their results must not be pooled or treated as independent replications.

| Mapping | Label in first task | Label in second task | Records |
|---|---|---|---|
| LP2 to LP3 | back_col | lost | 1 |
| LP2 to LP3 | back_col | moved | 4 |
| LP2 to LP3 | back_col | slightly_moved | 2 |
| LP2 to LP3 | front_col | lost | 2 |
| LP2 to LP3 | front_col | moved | 4 |
| LP2 to LP3 | left_col | moved | 4 |
| LP2 to LP3 | left_col | slightly_moved | 5 |
| LP2 to LP3 | normal | ok | 20 |
| LP2 to LP3 | right_col | moved | 3 |
| LP2 to LP3 | right_col | slightly_moved | 2 |
| LP4 to LP5 | collision | bottom_collision | 26 |
| LP4 to LP5 | collision | collision_in_part | 33 |
| LP4 to LP5 | collision | collision_in_tool | 13 |
| LP4 to LP5 | normal | normal | 24 |
| LP4 to LP5 | obstruction | bottom_obstruction | 21 |
| LP2 to LP5 | back_col | (sequence absent) | 1 |
| LP2 to LP5 | back_col | collision_in_part | 3 |
| LP2 to LP5 | back_col | collision_in_part / collision_in_tool | 2 |
| LP2 to LP5 | back_col | collision_in_tool | 1 |
| LP2 to LP5 | front_col | collision_in_part | 5 |
| LP2 to LP5 | front_col | collision_in_tool | 1 |
| LP2 to LP5 | left_col | collision_in_part | 2 |
| LP2 to LP5 | left_col | collision_in_tool | 7 |
| LP2 to LP5 | normal | normal | 20 |
| LP2 to LP5 | right_col | collision_in_part | 2 |
| LP2 to LP5 | right_col | collision_in_tool | 3 |

## Other leakage checks

- **Preprocessing:** variance filtering, scaling and feature selection are pipeline steps fitted on training records only. An automated test confirms this.
- **Selection:** an automated test changes outer-test labels and confirms that the inner-loop selection does not change.
- **Label leakage:** features are computed only from the 15x6 sensor window. Record IDs, file position and labels are not model inputs.
- **Test-set contamination:** Handover validation and test archives were listed but their sensor arrays were not read, and no model used them.
- **Remaining risk:** the raw files have no trial or session identifiers, so unrecorded session effects cannot be ruled out.
