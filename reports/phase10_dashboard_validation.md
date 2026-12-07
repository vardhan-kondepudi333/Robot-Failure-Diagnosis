# Phase 10C: Dashboard Validation

Date: 2026-11-21

## 1. Where the dashboard was tested

| Environment | What was run | Result |
|---|---|---|
| Linux VM on the user's machine (Python 3.12.16, Streamlit 1.67.0, scikit-learn 1.9.1) | 96 dashboard tests in `tests/test_phase8b_dashboard.py`, run with Streamlit AppTest as part of the full suite (577 tests) | 96 / 96 PASS |
| Linux VM on the user's machine | `reports/phase10_tools/interface_rejection_checks.py`: unsupported dataset, task and model requests | 5 / 5 PASS |
| Linux cloud container (Python 3.12, Streamlit 1.67.0, headless Google Chrome via Playwright) running a byte-identical copy of the dashboard code and the saved models | `reports/phase10_tools/browser_validation.py`: live browser clicks through workflows A to E | 33 / 33 PASS on the final run (see section 4 for the first run) |
| **Windows 11, user's own browser** | Not available to me | **NOT TESTED. Windows validation is PENDING.** Follow `reports/phase10_windows_setup_guide.md` §8. |

The cloud copy was checked file by file before testing. The SHA-256 values of all 41 dashboard and `health_monitoring` source files and all 22 model files under `models/saved/phase5`, `phase7` and `phase8a` matched the D: drive project. The only difference is that 5 legacy pre-Phase-5 model files in `models/saved/` were not in the cloud copy; the dashboard does not load them.

A browser test in Linux is not evidence that the dashboard works on Windows 11. Paths, the Python 3.14 install and Windows-specific packages can behave differently.

## 2. Page load test (all 12 pages)

| # | Page | Status | Evidence |
|---|---|---|---|
| 1 | System Overview | PASS | 0 exceptions; `figures/phase10/validation/page_01.png` |
| 2 | Dataset & Robot Selection | PASS | 0 exceptions; page_02.png |
| 3 | Failure Classification | PASS | 0 exceptions; page_03.png |
| 4 | Health Monitoring | PASS | 0 exceptions; page_04.png |
| 5 | Anomaly Detection | PASS | 0 exceptions; page_05.png |
| 6 | Severity Assessment | PASS | 0 exceptions; page_06.png |
| 7 | Explainable AI | PASS | 0 exceptions; page_07.png |
| 8 | Model Performance | PASS | 0 exceptions; page_08.png |
| 9 | Cross-Robot Analysis | PASS | 0 exceptions; page_09.png |
| 10 | Dataset Explorer | PASS | 0 exceptions; page_10.png |
| 11 | Sensor Visualisation | PASS | 0 exceptions; page_11.png |
| 12 | Prediction History | PASS | 0 exceptions; page_12.png |
| – | Home page opens | PASS | loaded in 2.5 s |
| – | Browser JavaScript errors in the whole run | PASS | 0 page errors |

## 3. Workflow results

### Workflow A: Failure classification

| Test | Status | Evidence |
|---|---|---|
| UCI LP1, demonstration sample LP1_000 | PASS | Output: Monitoring status NORMAL, predicted category `normal`, confidence 1.000 (uncalibrated), anomaly score 0.5325 vs threshold 0.5435, experimental severity 0.842. Screenshot A1_classification.png |
| UCI LP1, CSV upload of a valid 15 × 6 window (`browser_fixtures/valid_uci.csv`) | PASS | Predicted category shown, 0 exceptions |
| KUKA contact classification, demonstration sample | PASS | Predicted category shown, 0 exceptions |
| Handover, demonstration trial (trial0002, recorded label "no approach") | PASS | Predicted category shown; screenshot A4_handover.png |

### Workflow B: Anomaly detection, health monitoring and severity

| Test | Status | Evidence |
|---|---|---|
| Anomaly Detection page, default detector, demonstration sample | PASS | NORMAL/ABNORMAL decision with score and threshold shown; B1_anomaly.png |
| Health Monitoring page, run | PASS | Status label shown, 0 exceptions |
| Severity Assessment, UCI only | PASS | Index shown with the word "experimental"; no damage claim |

### Workflow C: Explainable AI

| Test | Status | Evidence |
|---|---|---|
| UCI global feature importance | PASS | Importance table and chart shown |
| Handover: explanations that were never computed | PASS | Two **NOT EVALUATED** cards: "Tree-based / SHAP importance" and "Failure-category feature comparison". The page also states that importance is not physical causation. C_xai_handover.png |

### Workflow D: Exports

| Test | Status | Evidence |
|---|---|---|
| Prediction report CSV | PASS | 2,458 bytes; copy at `phase10_tools/report.csv` |
| Prediction report TXT | PASS | 2,516 bytes, includes limitation text; `phase10_tools/report.txt` |
| Prediction report PDF | PASS | 3,924 bytes, valid `%PDF` header; `phase10_tools/report.pdf` |
| Prediction history CSV | PASS | 7 rows exported, including rejected inputs; `phase10_tools/browser_history_export.csv` |

### Workflow E: Invalid input

| Test | Status | Message shown by the dashboard |
|---|---|---|
| Empty file | PASS | UNSUPPORTED INPUT: "The uploaded file is empty." |
| Missing columns (Fx, Fy, Fz only) | PASS | UNSUPPORTED INPUT: "Expected channels Fx, Fy, Fz, Tx, Ty, Tz; found Fx, Fy, Fz." |
| Wrong feature count (14 rows instead of 15) | PASS | UNSUPPORTED INPUT: "Expected 15 rows x 6 channels or 1 row of 90 values; received 14 x 6." |
| Invalid number ("abc" in Fz) | PASS | UNSUPPORTED INPUT: "column 'Fz' contains non-numeric text (for example 'abc')." |
| Unsupported dataset, browser | PASS | The UI cannot select one: the dataset list offers exactly the 7 registered datasets. |
| Unsupported dataset, interface | PASS | `prediction_status` REJECTED, message lists the registered datasets |
| Unsupported task, interface | PASS | REJECTED: "Task 'anomaly_detection' is not supported for additional_dataset_03." |
| Unsupported model, browser | PASS | Model selector offers only the one registered model per task; no fallback model exists |
| Unsupported model, interface (UCI and KUKA) | PASS | REJECTED: "Unknown model 'fake_model' ..." |
| Valid control request | PASS | COMPLETED, predicted class `normal` |

No invalid input crashed the app (0 Streamlit exceptions). Every rejection was also written to the prediction history.

## 4. First run: automation failures (disclosed)

The first browser run recorded **7 FAIL** results, in workflows A (3), C (1), D (1) and E (2). Every failure was a 30-second timeout inside the test script itself. The script looked for the older Streamlit drop-down element (`div[data-baseweb="select"]`), but Streamlit 1.67 renders drop-downs as ARIA combo boxes. A probe confirmed this, and the same run's screenshots showed the pages working. I changed only the test script's drop-down helper (and searched for the on-screen heading "PREDICTED CATEGORY"), then re-ran the whole script. **No dashboard code, model, threshold or result was changed.** The final run is the one reported above, with 33 PASS, 0 FAIL and 0 NOT TESTED.

## 5. Not tested

| Item | Status | Reason |
|---|---|---|
| Dashboard on Windows 11 in the user's browser | NOT TESTED | No access to the Windows desktop session. Checklist in the Windows setup guide. |
| Python 3.14 on Windows with Streamlit 1.67 | NOT TESTED | Same reason. Phase 8A tests passed on the user's Python 3.14 earlier, but the Phase 8B dashboard has not been run there. |
| Every dataset × task × input-method combination in the browser | NOT TESTED | The browser run covers representative paths. The 96 AppTest tests cover all 17 tasks at function level. |
| Manual-entry editing in the browser | NOT TESTED | Covered only by AppTest/unit tests. |
| Small screens and mobile layouts | NOT TESTED | Viewport was 1500 × 2200. |
