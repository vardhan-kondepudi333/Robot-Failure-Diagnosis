# Phase 10B: Windows 11 Setup and Run Guide

**Windows validation status: PENDING USER ACTION.** Everything in Phase 10 was run in Linux. Nothing in this guide has been executed on your Windows 11 machine yet. Work through §8 and tick each line.

Project folder: `D:\robot+execution+failures (2)`

The folder name contains `+`, a space and brackets, so **always put it in double quotes** in PowerShell.

## 1. What you need

| Item | Recommended | Notes |
|---|---|---|
| Windows | Windows 11 | |
| Python | **3.12** (tested) | Your PC has Python 3.14. The Phase 8A tests passed on 3.14 earlier, but the dashboard has not been tested on 3.14. If any package fails to install on 3.14, install Python 3.12 from python.org and use the `py -3.12` commands below. |
| Disk | No extra space for running | The dashboard reads `dashboard/demo_data` and the processed tables. It does not unpack the raw archives. |
| Browser | Edge or Chrome | The dashboard opens at http://localhost:8501 |
| Internet | Only for `pip install` | The dashboard itself runs offline. |

## 2. Open PowerShell in the project folder

```powershell
cd "D:\robot+execution+failures (2)"
```

If later steps say that running scripts is disabled, run this once (it affects only your user account):

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

## 3. Create a virtual environment (first time only)

With Python 3.12 (recommended):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
```

Or with your existing Python 3.14:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

The prompt should now start with `(.venv)`. The `.venv` folder must **not** be copied into the submission package.

## 4. Install packages (first time only)

Install the exact tested versions. The saved models were written with scikit-learn 1.9.1.

```powershell
python -m pip install --upgrade pip
python -m pip install -r reports\phase10_tools\requirements_tested.txt
```

If an exact version is not available for your Python version, fall back to the original ranges, then check scikit-learn:

```powershell
python -m pip install -r requirements.txt
python -c "import sklearn; print(sklearn.__version__)"
```

If that does not print `1.9.1`, run `python -m pip install scikit-learn==1.9.1`. If that also fails, switch to Python 3.12 (§3).

## 5. Run the dashboard

```powershell
cd "D:\robot+execution+failures (2)"
.\.venv\Scripts\Activate.ps1
streamlit run dashboard\app.py
```

Your browser should open http://localhost:8501. If it does not, open that address yourself. The terminal must stay open while you use the dashboard.

## 6. Stop and restart

- **Stop:** click the PowerShell window and press `Ctrl + C`. Close the browser tab.
- **Restart:** run the three commands in §5 again.
- **Clear the prediction history:** stop and restart, or open a new browser session. History is kept per browser session.

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `cd` says the path is not found | Use quotes: `cd "D:\robot+execution+failures (2)"` |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`, then try again |
| `streamlit` is not recognised | Activate the venv first, or run `python -m streamlit run dashboard\app.py` |
| `Port 8501 is already in use` | Close the other Streamlit window, or run `streamlit run dashboard\app.py --server.port 8502` and open http://localhost:8502 |
| A page shows MODEL UNAVAILABLE or a checksum message | A model file is missing or changed. Do **not** retrain. Restore the file from the original project or backup and check it with `python reports\phase10_tools\integrity_audit.py` |
| `InconsistentVersionWarning` or an error while loading a model | scikit-learn is not 1.9.1. Install `scikit-learn==1.9.1`. |
| A package fails to build on Python 3.14 (for example pyarrow or reportlab) | Use Python 3.12 (§3) |
| `ModuleNotFoundError: dashboard` | You are not in the project root. `cd` there first. |
| Windows Defender or firewall pop-up | Allow access on **private networks only**. The app listens on localhost only (`.streamlit/config.toml`). |
| Browser opens but stays blank | Wait 10–20 s on the first start, then refresh with F5 |

## 8. Manual Windows validation checklist (fill in PASS / FAIL)

Record the result of each line. Take a screenshot of any FAIL.

| # | Step | Expected | Result |
|---|---|---|---|
| W1 | `python --version` in the venv | 3.12.x or 3.14.x | |
| W2 | `python -c "import sklearn, streamlit; print(sklearn.__version__, streamlit.__version__)"` | `1.9.1 1.67.0` (Streamlit may be newer if you used ranges) | |
| W3 | `python reports\phase10_tools\integrity_audit.py` | 17/17 model checksums match, 12 pages | |
| W4 | `python -m pytest tests -q` | `577 passed`, 0 failed (1 warning is expected) | |
| W5 | `python reports\phase10_tools\check_raw_checksums.py` (several minutes) | `size_bad 0, hash_bad 0, hash_skipped 0` | |
| W6 | `streamlit run dashboard\app.py` | Browser opens at localhost:8501, no red error box | |
| W7 | Click each of the 12 pages in the sidebar | Every page loads without a red error box | |
| W8 | Failure Classification → UCI, LP1, demonstration sample LP1_000 → Run classification | Monitoring status NORMAL, predicted category `normal` | |
| W9 | Same page → record LP1_018 → Run | Predicted category shown, recorded label `collision` in the record caption | |
| W10 | Download report (CSV), (TXT), (PDF) | Three files save and open | |
| W11 | A. CSV upload → `reports\phase10_tools\browser_fixtures\empty.csv` | UNSUPPORTED INPUT: "The uploaded file is empty." | |
| W12 | Upload `missing_columns.csv`, `wrong_count.csv`, `invalid_numbers.csv` | UNSUPPORTED INPUT with a clear message each time; no crash | |
| W13 | Upload `valid_uci.csv` → Run | Predicted category shown | |
| W14 | Anomaly Detection → Run anomaly detector | NORMAL or ABNORMAL with score and threshold | |
| W15 | Severity Assessment → Calculate | Index shown and labelled experimental | |
| W16 | Explainable AI → Dataset: Handover | Two cards labelled NOT EVALUATED | |
| W17 | Prediction History → Export history to CSV | CSV saves with one row per run, including rejected inputs | |
| W18 | `Ctrl + C` in PowerShell, then run §5 again | Server stops, then restarts normally | |

When all lines pass, change the Windows item in `reports/PHASE10_FINAL_COMPLETION_REPORT.md` from PENDING USER ACTION to COMPLETED and note the date.
