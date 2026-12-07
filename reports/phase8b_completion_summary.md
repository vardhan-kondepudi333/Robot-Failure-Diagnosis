# Phase 8B Completion Summary

| Acceptance criterion | Status |
|---|---|
| 1. Dashboard starts | COMPLETED (AppTest and live server) |
| 2. All navigation pages work | COMPLETED: 12 of 12, 0 exceptions |
| 3. Registry loads correctly | COMPLETED: 7 datasets, 17 tasks |
| 4. Correct preprocessing routing | COMPLETED (validation scores reproduce exactly) |
| 5. Available models load | COMPLETED: 17 of 17 pass SHA-256 checks |
| 6. Supported predictions work | COMPLETED for every registered task |
| 7. Invalid inputs rejected | COMPLETED |
| 8. Anomaly detection where supported | COMPLETED: 6 Phase 8A + 4 Phase 5 detectors |
| 9. Severity where supported | COMPLETED: UCI only, experimental; others NOT AVAILABLE |
| 10. Explainability where supported | COMPLETED; missing methods marked NOT EVALUATED |
| 11. Performance charts show actual results | COMPLETED (read from saved files) |
| 12. Cross-robot results honest | COMPLETED: "not demonstrated" |
| 13. Prediction history | COMPLETED |
| 14. Report export | COMPLETED: CSV, TXT, PDF per prediction; CSV history |
| 15. All existing tests pass | COMPLETED: 577 passed (481 existing + 96 new), 1 warning |
| 16. Documentation | COMPLETED |

## Launch (from the project folder)

```
pip install -r requirements.txt
streamlit run dashboard/app.py
```

## What was built

- `dashboard/`: Streamlit application with 12 pages, 7 services and 8 components, using the existing `MultiDatasetPredictionInterface` for every prediction.
- `dashboard/demo_data/`: about 9 MB of cached training and validation recordings for the sensor page.
- `.streamlit/config.toml`: dark theme, localhost binding, 25 MB upload limit.
- `tests/test_phase8b_dashboard.py`: 96 tests.
- Seven Phase 8B reports and screenshots in `reports/figures/phase8b/`.

## Unchanged

No model was trained, refit or edited. Phase 7 frozen files and every registered model file still match their recorded SHA-256. No test data were used for any choice in the dashboard.

## Remaining limitations

- Recorded-data analysis only: no live robot connection, no prediction of future failures, no remaining useful life.
- No unified health score exists, so none is shown.
- Severity is an experimental, dimensionless index for UCI only.
- Confidence values are uncalibrated.
- Several served models are weak (voraus-AD unseen settings 0.300, AURSAD 0.494, UR3 anomaly ROC-AUC 0.583, AURSAD anomaly recall 0.049, ME-AD task 3 recall 0.020). The dashboard shows them as they are.
- Cross-robot generalisation is not demonstrated and cross-dataset transfer is not supported.
- Phase 8A datasets accept engineered feature rows; raw-signal upload is supported for UR3 and KUKA only. voraus-AD, AURSAD and ME-AD raw recordings need their Phase 8A modules to build features first.
- Demonstration records that were used to fit a model only illustrate the output and are not evidence of accuracy.
- Tested on Linux with Python 3.12; not launched on the Windows 11 machine within this session.
- Temporary transfer files from this session remain in `scratch/` (`phase8b_pkg.tar.gz`, `phase8b_snapshot.tar.gz`, helper scripts) and `dashboard/demo_data/voraus/_part_*.parquet`; they can be deleted.
