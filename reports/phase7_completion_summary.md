# Phase 7 Completion Summary

| Work item | Status |
|---|---|
| Training archive download and checksum | COMPLETED |
| Flat-recording exclusion rule | COMPLETED |
| Handover failure classification | COMPLETED |
| One-time test evaluation | COMPLETED |
| Cross-robot generalisation | COMPLETED: not demonstrated |
| Handover explainability | COMPLETED, EXPERIMENTAL |
| Unified prediction interface | COMPLETED for UCI and Handover |
| Automated tests | COMPLETED: 313 passed, 1 warning |

## Main result

The selected model reached macro F1 **0.487** (95% CI 0.402 to 0.565) and accuracy **0.500** on 148 test trials.

## Data used

| Partition | Labelled | Used | Excluded as flat |
|---|---|---|---|
| Training | 337 | 327 | 10 |
| Validation | 101 | 100 | 1 |
| Test | 151 | 148 | 3 |

All 14 excluded recordings are from Toyota HSR. The rule depends only on the wrench signal: a recording is excluded when all six channels are constant.

## Methodological decisions

1. Flat recordings were excluded from every partition using one rule fixed before training.
2. `human_activity.npy`, `robot_actions.npy` and trial duration were not model inputs. The 8 `integrated_square` features were removed because they grow with recording length.
3. Models were fitted only on training trials, and validation trials were used only for selection. Neither validation nor test trials were used to fit a final model.
4. The bundle and manifest were frozen before test features were extracted. The evaluation code was rehearsed on validation data, and test predictions were saved before metrics were calculated.
5. The older tests that expected the archive to be missing were updated for the new data state.

## Limitations

- The dataset has no participant identifiers, so the datasheet's subject-based split could not be verified, and confidence intervals resample trials rather than participants.
- Median recording length differs by partition: training 17.7 s, validation 10.3 s and test 10.0 s.
- Only wrench signals were used. Video and joint streams were not evaluated.
- The model classifies completed recordings. It does not predict failure in advance or work in real time.
- Prediction confidence is not calibrated, and wrench units are undocumented.
- Performance is much weaker on Kinova Gen3 and on robot-to-human handovers.

## Reports

- `reports/phase7_handover_model_results.md`
- `reports/phase7_cross_robot_results.md`
- `reports/phase7_test_results.txt`
- `reports/phase7_artifacts/`
