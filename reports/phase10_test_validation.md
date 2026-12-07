# Phase 10D: Automated Test and Integrity Validation

Date: 2026-11-21

## 1. Environment

| Item | Value |
|---|---|
| Machine | Linux VM on the user's computer, reading the project directly from `D:\robot+execution+failures (2)` |
| Operating system | Linux (**not Windows 11**) |
| Python | 3.12.16 (`$HOME/venv`) |
| Key packages | numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.9.1, joblib 1.6.0, shap 0.54.1, pytest 9.2.0, streamlit 1.67.0, plotly 7.1.0, reportlab 5.1.0, pyarrow 26.0.1, h5py 3.16.0 |
| Command | `python -m pytest tests -q -p no:cacheprovider -rA --junitxml=reports/phase10_tools/pytest_junit.xml` |
| Full output | `reports/phase10_test_output.txt`, `reports/phase10_tools/pytest_junit.xml` |

## 2. Test totals

| Measure | Phase 10 run | Phase 8B/9 baseline | Status |
|---|---|---|---|
| Tests collected | 577 | 577 | Same |
| Passed | 577 | 577 | Same |
| Failed | 0 | 0 | Same |
| Errors | 0 | 0 | Same |
| Skipped | 0 | 0 | Same |
| Warnings | 1 | 1 | Same |
| Run time | 46.4 s | – | – |

**All tests passed in this environment.** No test was edited, skipped or deselected for Phase 10.

### The one warning

`sklearn/model_selection/_split.py: UserWarning: The least populated class in y has only 3 members, which is less than n_splits=5`, raised in `tests/test_leakage_and_splits.py`. It comes from a small synthetic fixture with only 3 members in one class. It does not affect any reported result, and it was present before Phase 10. A Streamlit "missing ScriptRunContext" log line also appears during AppTest; Streamlit's own message says it can be ignored in bare mode, and pytest does not count it as a warning.

## 3. Tests per file

| File | Tests | Passed |
|---|---|---|
| test_anomaly_severity.py | 2 | 2 |
| test_data_loader.py | 4 | 4 |
| test_feature_engineering.py | 2 | 2 |
| test_leakage_and_splits.py | 1 | 1 |
| test_me_ad.py | 32 | 32 |
| test_model_pipeline.py | 3 | 3 |
| test_phase5_anomaly_severity.py | 20 | 20 |
| test_phase5_engine.py | 45 | 45 |
| test_phase5_features.py | 32 | 32 |
| test_phase5_leakage.py | 27 | 27 |
| test_phase5_nested.py | 14 | 14 |
| test_phase5_reports.py | 28 | 28 |
| test_phase6_handover.py | 78 | 78 |
| test_phase7_handover.py | 57 | 57 |
| test_phase8a_datasets.py | 88 | 88 |
| test_phase8a_extended.py | 48 | 48 |
| test_phase8b_dashboard.py | 96 | 96 |
| **Total** | **577** | **577** |

## 4. Checksums and integrity

Tools: `reports/phase10_tools/integrity_audit.py` and `reports/phase10_tools/check_raw_checksums.py` (both read-only).

| Check | Result | Status |
|---|---|---|
| Registered datasets with raw and processed data present | 7 / 7 | PASS |
| Served model files: SHA-256 vs registry / Phase 7 frozen manifest | 17 / 17 match | PASS: **model checksums unchanged** |
| Feature count in each model bundle vs registry | 17 / 17 consistent (UCI 122, 122, 122, 90, 122; Handover 130; UR3 39; voraus-AD 650; KUKA 56; AURSAD 105; ME-AD 48) | PASS |
| Dashboard pages | 12 / 12 present | PASS |
| Raw dataset files listed in `data/metadata/checksums.json` | 56 / 56 present with the recorded size | PASS |
| Raw files fully re-hashed (≤ 150 MB) | 43 / 43 SHA-256 match | PASS |
| Raw files > 150 MB (13 files, about 31 GB: voraus-AD parquet, 7 KUKA joint CSVs, AURSAD.h5, ME-AD.zip, 3 Handover archives) | Size matches; hash not recomputed | **NOT TESTED** (each call has a 180-second limit) |

The first integrity script reported "0 raw files checked" because it read the wrong structure in `checksums.json`; the file entries are stored under a `files` key. I wrote `check_raw_checksums.py` to read that structure. That is a bug in my audit tool, not in the data.

To finish the raw hash check on Windows (several minutes):

```powershell
cd "D:\robot+execution+failures (2)"
python reports\phase10_tools\check_raw_checksums.py
```

The expected final line reports `hash_bad: 0` with `hash_skipped: 0`.

## 5. Results files

`reports/phase10_final_results_verification.md`: 21 / 21 key values match their source files. No result, threshold or locked test-set file was modified in Phase 10.

## 6. Not tested

- **The test suite on Windows 11 with Python 3.14: NOT TESTED in Phase 10.** Earlier, 481 tests (Phase 8A level) passed on the user's Python 3.14. The 96 Phase 8B dashboard tests have never been run on Windows. Run `python -m pytest tests -q` on Windows (setup guide §8) and record the result.
