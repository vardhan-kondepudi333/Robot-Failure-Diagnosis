<!-- phase7-notice -->
> **Phase 7 update:** this Phase 6 report describes the project before the training archive was added. Current results are in `reports/phase7_completion_summary.md`.

# Handover Model Results

**Status: BLOCKED — TRAINING SENSOR DATA MISSING**

| Stage | Status | Reason |
|---|---|---|
| Train candidate models | BLOCKED | 2 of 337 training trials have sensor data |
| Validation-based model selection | BLOCKED | No trained candidates exist |
| Single test evaluation | NOT EVALUATED | No frozen model exists |
| Accuracy, F1, precision, recall, balanced accuracy, ROC-AUC, confusion matrix | NOT EVALUATED | No model was trained |
| Global and local explainability | NOT EVALUATED | No model was trained |
| Platform-specific feature importance | NOT EVALUATED | No model was trained |

Validation and test recordings were not used for training. No metric has been reported because none can be measured.

`handover.dataset_loader.require_training_data` stops any training run until the complete archive passes validation.
