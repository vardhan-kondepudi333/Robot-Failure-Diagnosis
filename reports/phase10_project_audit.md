# Phase 10A: Final Project Audit

Date: 2026-11-21 · Project root: `D:\robot+execution+failures (2)`

Method: read-only inspection of the project folder, the dataset registry (`data/metadata/dataset_registry.json`), the model files, the reports and the test suite. Before any Phase 10 change, a backup was made in `backups/pre_phase10_20261121/` (README.md, requirements.txt, `.streamlit/`, phase9_final_project_report.md). Phase 10 added new files only. It did not edit, move or delete any existing code, model, dataset, result or report.

## 1. Structure

| Folder / file | Purpose | Status |
|---|---|---|
| `data/raw`, `data/processed`, `data/metadata` | Raw downloads, processed tables, registry and checksums (about 21 GB) | Present |
| `training_set.tar.gz`, `val_set.tar.gz`, `test_set.tar.gz`, `*_labels.tar.gz`, `sample_training_set.tar.gz` | Handover raw archives (about 12 GB) | Present |
| `robot+execution+failures/` | Original UCI download (duplicate of `data/raw/UCI_Robot_Failures`) | Present; see cleanup |
| `preprocessing/`, `feature_engineering/`, `models/`, `anomaly_detection/`, `severity_estimation/`, `explainable_ai/`, `evaluation/`, `handover/`, `additional_datasets/` | Research pipeline code by phase | Present |
| `models/saved/phase5`, `phase7`, `phase8a` | Frozen served models (22 files) | Present, checksums match |
| `models/saved/*.joblib` (5 files) | Pre-Phase-5 legacy models | Present, not served |
| `health_monitoring/` | Unified and registry prediction interfaces | Present |
| `dashboard/` | Streamlit app: 12 pages, components, services, demo data | Present |
| `tests/` | 17 test files, 577 tests | All pass (Linux) |
| `reports/` | Phase 1–10 reports, artifacts and figures | Present |
| `backups/` | Six pre-phase backups | Present |
| `scratch/` | Transfer packages and helper scripts | Temporary; see cleanup |
| `robot_health_intelligence_inspection/` and `.zip` | Early nested copy of the project | Superseded; see cleanup |

## 2. Datasets (registry is the source of truth)

| Dataset | Robot | Tasks | Raw | Processed |
|---|---|---|---|---|
| UCI Robot Execution Failures | Not named in documentation | LP1–LP5 classification (plus embedded Isolation Forest detectors validated for LP1, LP2, LP4 and LP5) | Yes | Yes |
| Handover Failure Detection | Toyota HSR, Kinova Gen3 | Outcome classification | Yes | Yes |
| UR3 CobotOps | Universal Robots UR3 | Grip lost, protective stop (classification); abnormal state (anomaly) | Yes | Yes |
| voraus-AD | Yu-Cobot 6-axis collaborative arm | Failure diagnosis on unseen settings (classification); anomaly detection | Yes | Yes |
| KUKA LWR4+ Joint Torque Collisions | KUKA LWR4+ 7-axis arm | Contact classification | Yes | Yes |
| AURSAD | Universal Robots UR3e with OnRobot Screwdriver | Screw failure diagnosis (classification); anomaly detection | Yes | Yes |
| ME-AD | Mitsubishi Electric RV-7FM-D1-S15 6-axis arm | Official tasks 1, 3, 7 (anomaly detection) | Yes | Yes |

Totals: **7 integrated datasets, 17 registered tasks (11 classification, 6 anomaly detection).** 17 / 17 model checksums match, and 17 / 17 feature counts match the registry.

## 3. Results and claims

- 21 / 21 key Phase 9 numbers match their source files (`phase10_final_results_verification.md`).
- All required limitations are present in the Phase 9 documents and the dashboard: no live robot connection, no future-failure prediction or remaining useful life, an experimental UCI-only severity index, no demonstrated cross-robot generalisation, optimistic voraus-AD repeated-settings results, AURSAD duplicates, and ME-AD failure on unseen operations.

## 4. Issues found (explained, not silently changed)

| # | Finding | Risk | Action in Phase 10 |
|---|---|---|---|
| 1 | The project title in `requirements.txt` and old README sections says "Failure **Prognosis**". The work does diagnosis on recorded data, not prognosis. | An examiner may read the title as a claim. | Not edited. The final report and viva guide explain that prognosis was the original goal and was **not achieved**. Recommend saying "diagnosis" when presenting. |
| 2 | `requirements.txt` uses `>=` ranges. The models were saved with scikit-learn 1.9.1, and a different version may warn or fail when loading. | Install drift on Windows. | Original not edited. The submission package has `Requirements/requirements.txt` pinned to the tested versions. |
| 3 | The old README section still shows a "Phase 1 Completed" badge. | Cosmetic, outdated. | Recorded in the cleanup recommendations. |
| 4 | Duplicate data: `robot+execution+failures/` vs `data/raw/UCI_Robot_Failures`; nested project copy and its zip. | Confusion, wasted space. | Recommended, not deleted. |
| 5 | `dashboard/demo_data/voraus/_part_00..06.parquet` are leftover intermediate files. | About 1 MB of clutter. | Recommended for removal after checking; not deleted. |
| 6 | `scratch/` holds transfer tarballs (about 55 MB). | Clutter. | Recommended for removal after submission; not deleted. |
| 7 | 13 raw files over 150 MB were size-checked but not re-hashed. | Integrity not fully proven. | Command given in the Windows guide; marked NOT TESTED. |
| 8 | The dashboard and tests have not been run on Windows 11 in Phase 10. | Unknown Windows-specific problems. | Marked PENDING USER ACTION, with a checklist. |
| 9 | `_incoming/download_errors.log` records a curl connection reset during an early download. | The file it refers to was later downloaded and size-checked. | Recorded only. |

## 5. Verdict

The research content, models, results and dashboard are internally consistent and verified in Linux. Before submission, the project still needs the user's own Windows run (dashboard, tests and full raw hash) and a decision on the cleanup items.
