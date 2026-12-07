# Phase 10L: Cleanup Recommendations

Date: 2026-11-22. **Nothing was deleted, moved or changed.** Each candidate was checked for references in code, tests, `data/metadata/checksums.json`, the registry and the reports. Where I was uncertain, the recommendation is to keep the file. Deleting is your decision. Do it only after the Windows checks in `reports/phase10_windows_setup_guide.md` §8 have passed, and after making a backup copy of the whole folder.

Legend: **Referenced?** = used by the app, tests, checksum manifest or reports. **Safe?** Yes / No / Uncertain.

| # | Path | Purpose | Referenced? | Safe to remove? | Recommendation |
|---|---|---|---|---|---|
| 1 | `scratch/phase8b_pkg.tar.gz` | Transfer package used to copy Phase 8B files onto the D: drive | No | Yes | Remove after submission; the files it carried are already unpacked in the project |
| 2 | `scratch/phase8b_snapshot.tar.gz` | Snapshot used to copy the project to the test environment | No | Yes | Remove after submission |
| 3 | `scratch/phase9_pkg.tar.gz` | Transfer package for Phase 9 reports and figures | No | Yes | Remove after submission |
| 4 | `scratch/p10a.tar.gz` | Transfer package for the Phase 10 validation evidence | No | Yes | Remove after submission |
| 5 | `scratch/phase8b_unpack.py` | Helper that unpacked the transfer packages | No (not used by app or tests) | Yes | Remove after the final package has been unpacked |
| 6 | `scratch/phase8b_smoke.py`, `scratch/phase8b_flow.py` | Ad-hoc dashboard checks from Phase 8B, superseded by `tests/test_phase8b_dashboard.py` and `reports/phase10_tools/browser_validation.py` | No | Yes | Remove, or keep as history; they do no harm |
| 7 | `dashboard/demo_data/voraus/_part_00.parquet` … `_part_06.parquet` | Intermediate column blocks written while building the voraus demo cache. The dashboard reads `signals.parquet` and `index.json`, not these files | Only by `dashboard/build_demo_cache.py`, which deletes them itself after finalising | Yes, once `dashboard/demo_data/voraus/signals.parquet` exists | Remove. They are leftovers from the interrupted cache build |
| 8 | `__pycache__/` folders (all) | Python bytecode caches (cpython-312 and cpython-314) | No | Yes | Safe to remove at any time; Python recreates them. Do not include them in the submission |
| 9 | `robot_health_intelligence_inspection/` and `robot_health_intelligence_inspection.zip` (≈ 14 MB) | Early nested copy of the project from the inspection stage | Not by current code or tests. Mentioned in `phase9_research_audit.md` and `phase9_consistency_audit.md` | Uncertain (history value) | Keep until after the viva, then archive it outside the project folder |
| 10 | `robot+execution+failures/` (original UCI download) | Duplicate of `data/raw/UCI_Robot_Failures` | **Yes**: listed in `data/metadata/checksums.json` and used by `tests/test_phase5_engine.py` | **No** | **Keep.** Removing it would break a test and the checksum manifest |
| 11 | `sample_training_set.tar.gz`, `datasheet.pdf`, `class_names.json`, `wrench_stats.json` | Handover sample archive and dataset metadata | Yes: `handover/dataset_loader.py`, `handover/dataset_report.py`, `additional_datasets/integrity_check.py` | No | Keep |
| 12 | `training_set.tar.gz`, `val_set.tar.gz`, `test_set.tar.gz`, `*_labels.tar.gz` (≈ 12 GB) | Handover raw data | Yes (checksums, Phase 6–7 pipeline) | No | Keep. Exclude them from the submission package (it does not copy archives) |
| 13 | `data/raw/*`, `data/processed/*` (≈ 21 GB) | Raw and processed datasets | Yes | No | Keep. Not copied into the submission |
| 14 | `backups/pre_*` (six folders, ≈ 55 MB) | Pre-phase backups, including `pre_phase10_20261121` | No (safety copies) | Uncertain | Keep until after final grading |
| 15 | `_incoming/download_errors.log` | Records one curl connection reset during an early download | No | Yes, but it is evidence of the download history | Keep (tiny); mention it if asked about data provenance |
| 16 | `reports/novelty_assessment.md` | Early novelty note, superseded by `phase9_research_gap.md` and `phase9_research_contributions.md` | Mentioned in the Phase 9 audits | Uncertain | Keep; do not submit it as a main document |
| 17 | `models/saved/*.joblib` (5 pre-Phase-5 models, e.g. `lp2_exp_d_combined_122_support_vector_machine.joblib`) | Legacy models from early experiments; not served | Not by the dashboard or registry. May be used by older phase reports or tests | Uncertain | Keep. They do not affect the served models (17/17 checksums match) |
| 18 | `logs/` | Run logs, e.g. `overnight_progress.json` | Referenced by the overnight execution summary | Uncertain | Keep |
| 19 | `README.md`: old "Phase 1 Completed" badge in the older section | Outdated text | n/a | n/a | Optional edit: remove the old badge line. The Phase 9 section at the top is current. Not changed in Phase 10 (backup in `backups/pre_phase10_20261121/`) |
| 20 | `reports/phase10_tools/browser_fixtures/*.csv`, `report.*`, `browser_history_export.csv` | Phase 10 test inputs and exported evidence | Yes: Phase 10 validation reports and the demo script | No | Keep |

## Suggested order, if you decide to clean up

1. Copy the entire project folder to an external drive.
2. Run the Windows checklist (setup guide §8) and confirm that everything passes.
3. Delete items 1–8 only.
4. Run `python -m pytest tests -q` again; expect 577 passed.
5. Leave items 9–20 as they are until after the viva.
