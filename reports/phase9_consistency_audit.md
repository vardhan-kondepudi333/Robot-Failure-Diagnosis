# Phase 9 Consistency Audit

Date: 2026-11-21. Automated checks: `reports/phase9_tools/check_consistency.py`, with results in `reports/phase9_consistency_checks.csv`. Re-run any time from the project root with `python reports/phase9_tools/check_consistency.py`.

| # | Check | Method | Result |
|---|---|---|---|
| 1 | Reported metrics match result files | 76 key values read from the Phase 5, 7 and 8A result files and searched for in the Phase 9 documents | **76/76 PASS** |
| 2 | No unsupported numbers | Every 3-decimal number (0.xxx) in all Phase 9 documents looked up among values in earlier result files and reports | **0 unmatched** |
| 3 | Preserved results | Handover macro F1 0.487, accuracy 0.500, 148 trials; voraus-AD unseen settings 0.300 | **PASS** (exact match to `test_metrics.csv`, `model_results.csv`) |
| 4 | Dataset names consistent | UCI Robot Execution Failures, Handover Failure Detection, UR3 CobotOps, voraus-AD, KUKA LWR4+ (Joint Torque Collisions), AURSAD, ME-AD used throughout; same as the registry | **PASS** |
| 5 | Model names consistent | Algorithms named as in `final_selected_models.csv`, `frozen_manifest.json` and `model_results.csv` | **PASS** |
| 6 | Failure category names | Taken from model bundles and registry (LP classes, handover outcomes, voraus categories, KUKA classes, AURSAD labels) | **PASS** |
| 7 | Citations exist | 29 references, each checked against publisher, DOI, IEEE Xplore, arXiv, ACM, JMLR, PMC or repository records; every in-text [L#] has an entry | **PASS** (0 missing) |
| 8 | References genuine | No reference was added without a verification record. The ME-AD author list comes from the Phase 8A registry; the release itself was confirmed on the MERL page | **PASS with note** |
| 9 | Figures match results | Data figures 3, 8-12 are generated directly from the result files by `build_figures.py`; no values typed by hand | **PASS** |
| 10 | No unsupported novelty claims | Searched for "novel algorithm", "state-of-the-art", "outperforms", "pioneer", "first ever", "physical severity index", "cross-robot generalisation was demonstrated", "accepted for publication" outside negations | **PASS**. One hit was a definition ("prognosis predicts future failure..." in Chapter 1 of the report), not a claim |
| 11 | No test data used for tuning | Phase 9 only reads saved results. Earlier phases: Phase 8A selection on validation (16/16 reproduced); Handover frozen before test features; UCI nested CV | **PASS** |
| 12 | Frozen results unmodified | Phase 9 wrote only new `phase9_*` files, `figures/phase9/` and `phase9_tools/`. SHA-256 of the Phase 7 bundle and all registered models re-checked on the project drive after delivery | **PASS** (see below) |
| 13 | Terminology | "Experimental Abnormality Severity Index", "diagnosis" (not prognosis), "macro F1", "held-out test", "nested CV" used consistently; corrected UCI feature names only | **PASS** |
| 14 | Datasets preserved | No raw or processed data file modified | **PASS** |

## Superseded earlier statements

The following earlier documents contain claims that Phase 9 does **not** reuse:

| Document | Statement | Status |
|---|---|---|
| `novelty_assessment.md` (Phase 1) | Multi-stage cascaded pipeline; hardware-agnostic sensor abstraction layer; physics-grounded attribution; Physical Severity Index calibrated on LP3; "pioneering" | Superseded: not implemented or withdrawn |
| README badge "Phase 1 Completed"; statement that the Handover training archive is missing | Out of date | Noted in the audit; a Phase 9 README section points to current reports |
| Original UCI selection scores and the AURSAD preliminary 0.538 | Optimistic or pre-deduplication | Replaced by nested and final results |

## Remaining caveats

- The literature review is not exhaustive. Gap statements say "not found in the reviewed sources".
- KUKA and UCI lack session identifiers, so residual session leakage cannot be excluded.
- The dashboard has not yet been launched on the Windows 11 project machine.
