# Phase 8B Testing Results

## Full suite

Command: `python -m pytest tests -q`
Result of the saved run: **577 passed, 1 warning in 49.21 s**. Actual output: `reports/phase8b_test_output.txt`.

- 481 existing Phase 5, 6, 7 and 8A tests: all pass (the same count and the same single sklearn warning as before Phase 8B).
- 96 new Phase 8B tests in `tests/test_phase8b_dashboard.py`: all pass.

Environment of this run: Linux VM on the project machine, Python 3.12.16, scikit-learn 1.9.1, Streamlit 1.67.0, Plotly 6.x, reportlab 4.x, operating directly on the project folder on drive D.

## Coverage of the 20 required areas

| # | Area | Tests |
|---|---|---|
| 1 | Dashboard startup | `test_app_starts_and_builds_twelve_pages`, `test_every_page_renders_without_exception` (12) |
| 2 | Registry loading | `test_registry_lists_only_integrated_datasets`, `test_unserved_models_are_not_offered` |
| 3 | Dataset selection | `test_unknown_dataset_and_task_are_rejected`, UI selection tests |
| 4 | Robot platform selection | `test_platforms_come_from_registry`, `test_wrong_platform_is_rejected` |
| 5 | Model loading | `test_every_registered_model_passes_integrity_and_loads` (17), `test_integrity_failure_blocks_model` |
| 6 | Preprocessing routing | `test_feature_schemas_are_dataset_specific`, `test_features_of_one_dataset_are_rejected_by_another`, `test_kuka_raw_window_uses_kuka_preprocessing`, `test_ur3_raw_rows_use_ur3_preprocessing`, `test_validation_scores_reproduce_through_dashboard_path` |
| 7 | CSV upload | UCI with/without header, feature batch, Handover recording |
| 8 | Manual input | UCI grid, ME-AD features, Handover refusal |
| 9 | Input validation | dimensions, missing values, non-numeric / formula text, headerless rows, column order, file type, binary, size limit |
| 10 | Failure classification | demo sample for all 11 classification tasks |
| 11 | Anomaly detection | demo sample for all 6 registry detectors; UCI LP3 NOT EVALUATED |
| 12 | Severity | UCI index equals the Phase 5 formula and its terms; NOT AVAILABLE elsewhere |
| 13 | Explainability | artifact presence for all phases |
| 14 | Performance display | Handover 0.487 / 0.500 / 148 and voraus-AD 0.300 preserved; confusion chart |
| 15 | Cross-robot display | all four differences negative with CIs below zero |
| 16 | Sensor plotting | one plot per dataset (7); cache and demo records contain no test partition |
| 17 | Prediction history | add, filter by dataset and platform, clear |
| 18 | CSV export | exported columns and rows |
| 19 | Report generation | 13 sections, PDF signature, CSV rows, required disclaimers |
| 20 | Error handling | rejected input, simulated scoring failure, missing model, wrong model identifier, frozen files unchanged |

UI click-through tests (Streamlit AppTest) also run classification for UCI, Handover and voraus-AD, health monitoring with companion tasks, anomaly detection, severity and history.

## Live application check

`streamlit run dashboard/app.py` was started on a copy of the project (code, models, processed data, reports and demo cache; raw archives excluded) and driven with headless Google Chrome:

- All 12 pages loaded with 0 Streamlit exceptions and 0 browser errors, before and after predictions.
- Classification on a demonstration sample: completed; the PDF report downloaded.
- CSV upload of a UCI window: completed. Upload of a 10 x 6 file: rejected as UNSUPPORTED INPUT ("Expected 15 rows x 6 channels ... received 10 x 6").
- Health monitoring, anomaly detection and severity calculation: completed.
- History export: 5 rows exported to CSV.

Screenshots: `reports/figures/phase8b/`.

## Not verified here

The application was not launched on the Windows 11 Python 3.14 installation itself, because this session cannot run programs there. All code is OS-independent (pathlib paths, no shell calls), and the same scikit-learn version is required. Run `pip install -r requirements.txt` then the launch command on Windows to confirm.
