# Phase 13 Completion Report

Status legend: DONE (evidence given), NOT TESTED (needs the Windows machine), NOT DONE (with reason).

| # | Item | Status | Evidence |
|---|---|---|---|
| 1 | Add new public datasets | NOT DONE | Downloads blocked in the Phase 13 environment (only GitHub/PyPI reachable); all datasets on D: already integrated. Candidates and procedure: `docs/DATA_ACQUISITION_GUIDE.md` |
| 2 | Experiment H: 81 new UCI features | DONE | `reports/phase13_artifacts/expH_*`; 0/10 significant after Holm |
| 3 | Experiment I: ensembles | DONE | `expI_*`; served scores reproduced exactly; 0/6 significant after Holm |
| 4 | Experiment J: robustness stress test (simulated) | DONE | `expJ_*`; clean level reproduces locked test macro F1 exactly |
| 5 | Phase 13 hypothesis family (16 tests, Holm) | DONE | `hypothesis_tests_phase13.csv`; Phase 12 family unchanged (27 tests, 11 significant) |
| 6 | Figures 20–21 | DONE | `reports/figures/phase13/`, `paper/figures/` |
| 7 | Dashboard page Evidence & Model Cards | DONE (cloud) / NOT TESTED (Windows) | Playwright: page and 5 tabs rendered, 0 exceptions |
| 8 | Tests | DONE (cloud) / NOT TESTED (Windows) | Cloud: 129 passed (Phase 8B + 11 + 13 files). Windows full suite expected 610 |
| 9 | Paper updated (RQ6–RQ7, C6, Table, Figs) | DONE | `paper/main.pdf`, 8 pages, no overfull boxes |
| 10 | Report, viva (Q29–Q33), slides (24), README | DONE | see files |
| 11 | Frozen models / locked results unchanged | DONE | `tests/test_phase13.py::test_frozen_phase8a_models_unchanged`, `test_phase11.py` checks |
| 12 | voraus-AD licence discrepancy (registry CC BY-NC-SA vs arXiv CC BY-NC-ND) | NOT RESOLVED | Recorded in the data guide; needs a check of the dataset's own licence file |
| 13 | Explained discrepancy: HGB majority-class on LP2/LP3 | DONE | Reported, not re-tuned (`phase13_strengthening.md` §3) |
