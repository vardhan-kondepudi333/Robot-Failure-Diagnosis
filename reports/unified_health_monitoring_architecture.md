<!-- phase7-notice -->
> **Phase 7 update:** this Phase 6 report describes the project before the training archive was added. Current results are in `reports/phase7_completion_summary.md`.

# Unified Health Monitoring Architecture

**Status: COMPLETED for UCI predictions. Handover input validation is COMPLETED. Handover prediction is BLOCKED.**

```text
predict(dataset, task, observation, robot_platform, model_id)
        |
        +-- UCI_ROBOT_EXECUTION_FAILURES --> existing LP1-LP5 engine --> prediction
        |
        +-- HANDOVER_FAILURE_DETECTION --> task, platform and wrench validation --> BLOCKED, no prediction
        |
        +-- anything else --> REJECTED
```

The datasets stay in separate pipelines because their sensor formats are incompatible. The interface is in `health_monitoring/unified_interface.py`, and the UCI engine is unchanged.

## Output fields

Dataset and version, task, robot platform, input validation status, prediction status, predicted failure category, confidence, anomaly score, experimental abnormality severity, important sensor features, model identifier, execution status and message.

## Executed examples

| Request | Input validation | Prediction status | Predicted category | Confidence | Model |
|---|---|---|---|---|---|
| UCI LP1 stored record | VALID | COMPLETED | collision | 1.000 | LP1-Extra_Trees-combined_122-6e8c9092965f |
| UCI input with 2 values | REJECTED | REJECTED | None | None | None |
| Handover valid synthetic signal | VALID | BLOCKED | None | None | None |
| Handover unsupported robot | REJECTED | REJECTED | None | None | None |
| Unsupported dataset | REJECTED | REJECTED | None | None | None |

The Handover example uses a synthetic signal to exercise validation only.
