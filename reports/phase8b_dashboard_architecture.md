# Phase 8B Dashboard Architecture

## Stack

Python, Streamlit (multipage via `st.navigation`), Plotly, Pandas, NumPy, scikit-learn 1.9.1 (the version the saved models were written with), joblib, pyarrow, reportlab (PDF reports). No ROS, Gazebo, hardware or internet access is needed at run time.

## Layout

```
dashboard/
    app.py                     entry point: page config, theme, sidebar, st.navigation
    config.py                  paths, upload limits, status vocabulary, design tokens
    navigation.py              12 pages in 3 sections (Monitoring, Research, Data)
    styles.py                  CSS and the dark Plotly template
    build_demo_cache.py        one-off builder of the raw-signal cache (train/val only)
    demo_data/                 cached recordings for the sensor page (~9 MB)
    pages/                     one module per page, each exposing render()
    components/
        metric_cards.py        headers, scope notes, metric cards
        charts.py              Plotly builders (importance, confusion, gauge, time series)
        tables.py              table helpers
        status_indicators.py   status badges and banners
        report_generator.py    13-section report as CSV, TXT, PDF
        selectors.py           shared dataset / platform / task selection
        input_panel.py         input methods A-D
        result_view.py         monitoring record display and downloads
    services/
        registry_service.py    reads dataset_registry.json (source of truth)
        model_service.py       model status, SHA-256 checks, bundle access via existing interfaces
        validation_service.py  CSV parsing, schema / dimension / order / missing-value checks, routing
        prediction_service.py  runs MultiDatasetPredictionInterface, builds monitoring records
        history_service.py     session-only history and CSV export
        data_service.py        permitted records, demo records, cached signals, explorer summaries
        results_service.py     reads saved Phase 5 / 7 / 8A evaluation files
.streamlit/config.toml         dark theme, localhost binding, 25 MB upload limit, no telemetry
tests/test_phase8b_dashboard.py
```

## Data flow for one prediction

1. `registry_service` lists integrated datasets and registered tasks.
2. `input_panel` collects input (demonstration sample, permitted record, CSV upload or manual entry).
3. `validation_service` checks dataset identifier, task, robot platform, file type, size, encoding, numeric content, dimensions, feature order and missing values, then applies the dataset's own preprocessing:
   UCI: 15 x 6 window, features built inside the Phase 5 engine.
   Handover: timestamped wrench, features built by `handover.feature_extraction` inside the Phase 7 interface.
   UR3 raw rows: `additional_datasets.ur3_cobotops.extract_features`.
   KUKA raw window: `additional_datasets.kuka_collisions.window_features`.
   Every Phase 8A dataset also accepts feature rows whose header names every registered feature.
4. `model_service` confirms the registered model file exists and matches its SHA-256. A failure gives MODEL UNAVAILABLE; no other model is substituted.
5. `prediction_service` calls `MultiDatasetPredictionInterface.predict` (and, for UCI, the same Phase 5 engine for the anomaly threshold and severity detail) and builds a record with only supported outputs.
6. `history_service` stores the record in the browser session; `report_generator` exports it.

## Reuse, not duplication

The dashboard contains no training code and no copy of any feature extractor. All preprocessing and scoring call existing project modules. The only new numerical code is presentation (statistics of plotted signals) and the severity term breakdown, which calls `ExperimentalAbnormalitySeverityIndex.components`.

## Security and safety

- Uploads are decoded as UTF-8 CSV text and parsed with pandas. They are never executed, unpickled or evaluated. Binary content, non-numeric cells (including spreadsheet-formula text) and oversized files are rejected.
- Upload limit: 25 MB (`RHM_MAX_UPLOAD_MB`, `.streamlit/config.toml`), batch limit 500 rows, raw-row limit 200 000.
- The server binds to `localhost`; usage statistics are disabled.
- History lives only in the session; no personal data is collected.
