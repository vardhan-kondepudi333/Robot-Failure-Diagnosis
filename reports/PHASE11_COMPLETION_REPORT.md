# PHASE 11: Completion Report

Date: 2026-12-02 · Project: `D:\robot+execution+failures (2)`

Labels: COMPLETED · PARTIALLY COMPLETED · PENDING USER ACTION · NOT TESTED · FAILED.

## Where the work ran

The Linux workspace on your PC could not start: it needs up to 17 GB of free disk space. All Phase 11 computing therefore ran in the cloud copy of the project (Python 3.13, scikit-learn 1.9.1). Before any file was replaced, the dashboard and model files on D: were checked byte for byte against that copy. The results were then written back to D:.

## Rules kept

- No frozen model file, threshold, locked test result or Phase 5–10 result file was changed. A new test re-checks the served model SHA-256 values and the locked headline numbers.
- Six existing files were edited (five dashboard files and one test file), plus the README. Each original is saved in `backups/pre_phase11_20261202/`.
- New experiments are labelled as new. Every result is reported, including the negative ones (B; the voraus-AD calibration; grip-loss replay; the abnormal-state detector).
- All six new references were checked against publisher or DOI records. No result was invented.

## Status

| # | Item | Status | Evidence |
|---|---|---|---|
| 1 | A. Cross-robot learning curve and CORAL | **COMPLETED** | `phase11/handover_adaptation.py`, `reports/phase11_artifacts/expA_*`, Figure 15 |
| 2 | B. MiniRocket and MultiRocket vs features | **PARTIALLY COMPLETED** | Done on UCI LP1–LP5 (`expB_*`, Figure 16). Not run on Handover or voraus-AD: their raw recordings (1.5–8.7 GB) were not reachable from the compute environment |
| 3 | C. Calibration and conformal prediction | **COMPLETED** | `expC_*`, `models/saved/phase11/calibration.json`, Figure 17. UCI not covered (no held-out calibration data) |
| 4 | D. Anomaly-score percentile | **COMPLETED** | `expD_anomaly_percentile.csv`, `models/saved/phase11/anomaly_reference.json` |
| 5 | E. Event-level replay | **COMPLETED** | `expE_*`, Figure 18 |
| 5b | F. voraus-AD: labelled samples from new settings | **COMPLETED** | `phase11/few_shot_shift.py`, `expF_*`, Figure 19: 0.300 → 0.763 with 50 samples |
| 5c | G. ME-AD: healthy cycles of new operations | **COMPLETED** | `expG_me_ad_fewshot.csv`, Figure 19: 0.75–1.00 ROC-AUC with 10 cycles, no fault labels (drift caveat) |
| 6 | Dashboard upgrades | **COMPLETED (Linux)** | 14 pages; calibrated confidence, 90% sets, percentile, report item 14. Live headless-Chrome check: both new pages and 3 classification paths render with 0 exceptions and 0 JavaScript errors. **Windows: NOT TESTED** |
| 7 | Tests | **PARTIALLY COMPLETED** | In the cloud copy: all 96 Phase 8B tests and all 22 Phase 11/12 tests pass. The other 30 failures there come from raw archives and old report files that the cloud copy does not contain. **The full 599-test run on your machine is PENDING USER ACTION** |
| 8 | Research report, paper draft, updated B.Tech report, viva addendum | **COMPLETED** | `reports/phase11_research_extensions.md`, `phase11_paper_draft.md`, `phase11_final_btech_report.md`, `phase11_viva_addendum.md` |
| 9 | Presentation | **COMPLETED** | `presentation/phase11_final_project_presentation.pptx` (22 slides, file validation passed, rendered and checked) and notes. The 18-slide Phase 10 deck is kept |
| 10 | GitHub and Zenodo package | **PENDING USER ACTION** | `CITATION.cff`, `.gitignore`, `GITHUB_AND_ZENODO_RELEASE.md` prepared. Choosing a licence, uploading and getting a DOI need your accounts |
| 12 | Research-level upgrade (Phase 12) | **COMPLETED** | `reports/phase12_research_level_upgrade.md`: IEEE-style paper `paper/main.pdf` (7 pages; tables generated from the results), 27 pre-declared paired tests with Holm correction (11 significant), corrected claims, threats to validity, model and dataset cards in `docs/`, `python -m phase11.run_all` |
| 11 | Submission folder refresh | **PENDING USER ACTION** | `build_submission.py` now includes the Phase 11 files. Run it once (command below) |

## What you must do

```powershell
cd "D:\robot+execution+failures (2)"
.\.venv\Scripts\Activate.ps1
python -m pytest tests -q                              # expect 599 passed (577 + 22)
python reports\phase10_tools\build_submission.py       # refresh the submission folder; expect 0 mismatches
streamlit run dashboard\app.py                          # check the Recorded Replay and Research Extensions pages
```

Then add your name to `CITATION.cff` and slide 1, and follow `GITHUB_AND_ZENODO_RELEASE.md` if you want to publish. Freeing at least 17 GB on your PC would let me run checks directly on your machine next time.
