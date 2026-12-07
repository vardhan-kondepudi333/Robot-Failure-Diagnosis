# Phase 12: Research-Level Upgrade

Date: 2026-12-02. This phase turns the project into a research-standard study. It adds no new models; every frozen model and every Phase 5–11 result is unchanged.

## 1. What a research-level study needs, and where it is now

| Requirement | Where it is |
|---|---|
| Explicit research questions and contributions | RQ1–RQ5 and C1–C5 in `paper/main.tex` §I |
| Venue-format paper | `paper/main.tex` → `paper/main.pdf` (7 pages, two columns). It uses the official IEEE class `IEEEtran.cls` automatically when that file is present (for example on Overleaf) and an equivalent two-column layout otherwise |
| Numbers that cannot drift from the results | Every paper table is generated from the result CSVs by `paper/build_tables.py`; the bibliography is built from the verified reference list |
| Positioning against prior work | Table 1 of the paper (prior results on the same data compared with this study) |
| Statistical rigour | One pre-declared family of 27 paired bootstrap tests (5,000 resamples each), with Holm–Bonferroni correction (§3 below, Table 7 of the paper) |
| Honest reporting | Negative and non-significant results kept; earlier wording corrected where the correction changed it (§4) |
| Threats to validity | Paper §VII: internal, construct, external and statistical-conclusion validity |
| Reproducibility | `python -m phase11.run_all` regenerates every Phase 11/12 result, figure, table and card; frozen models are SHA-256-verified; raw data are verified against `data/metadata/checksums.json` |
| Documentation of models and data | `docs/MODEL_CARDS.md` (17 tasks), `docs/DATASET_CARDS.md` (7 datasets), generated from the registry |
| Tests | `tests/test_phase11.py` (now 22 tests): checks that the statistics, paper tables and frozen results agree |

## 2. Research questions

- **RQ1.** How well do classical models diagnose failures across heterogeneous robot datasets under a leakage-aware protocol, and how much does the protocol change the conclusions?
- **RQ2.** How many labelled trials from a new robot recover cross-robot performance, and does CORAL help?
- **RQ3.** Do raw-signal random-convolution models outperform physics-informed features?
- **RQ4.** Can the confidence of frozen classifiers be made trustworthy, including for rare failure classes?
- **RQ5.** Does a small commissioning sample from a new setting or operation repair shift failures?

## 3. Hypothesis tests (`reports/phase12_artifacts/hypothesis_tests.csv`, produced by `phase11/hypothesis_tests.py`)

Each test scores two systems on identical evaluation units, then resamples those units: test trials (A), independent record groups (B), test rows (C), test samples (F), and class-stratified test cycles (G). The p-value is two-sided, Holm–Bonferroni is applied over all 27 tests, and α = 0.05.

| ID | Comparison (A − B) | Estimate | 95% CI | p | p (Holm) | Significant |
|---|---|---|---|---|---|---|
| A1 | HSR→Kinova: 32 labelled Kinova trials (pooled) vs zero-label pooled transfer | +0.358 | [+0.249, +0.452] | 0.0004 | 0.0108 | **yes** |
| A2 | Kinova→HSR: 8 labelled HSR trials (per-robot scaling) vs zero-label | +0.086 | [+0.007, +0.158] | 0.0328 | 0.2951 | no |
| A3 | HSR→Kinova, zero labels: CORAL vs no alignment | +0.103 | [+0.017, +0.196] | 0.0200 | 0.2496 | no |
| A4 | HSR→Kinova: all Kinova trials + HSR data vs Phase 7 within-Kinova model | +0.043 | [-0.103, +0.175] | 0.5527 | 1.0000 | no |
| A5 | HSR→Kinova: 32 labelled Kinova trials (pooled) vs Phase 7 within-Kinova model | -0.037 | [-0.151, +0.066] | 0.4803 | 1.0000 | no |
| B-LP1-MiniRocket | UCI LP1: MiniRocket vs Phase 5 feature-based nested CV | -0.050 | [-0.103, -0.010] | 0.0076 | 0.1140 | no |
| B-LP1-MultiRocket | UCI LP1: MultiRocket vs Phase 5 feature-based nested CV | -0.030 | [-0.079, +0.014] | 0.1840 | 1.0000 | no |
| B-LP2-MiniRocket | UCI LP2: MiniRocket vs Phase 5 feature-based nested CV | +0.053 | [-0.058, +0.154] | 0.3519 | 1.0000 | no |
| B-LP2-MultiRocket | UCI LP2: MultiRocket vs Phase 5 feature-based nested CV | +0.002 | [-0.103, +0.118] | 0.9350 | 1.0000 | no |
| B-LP3-MiniRocket | UCI LP3: MiniRocket vs Phase 5 feature-based nested CV | -0.206 | [-0.315, -0.043] | 0.0044 | 0.0704 | no |
| B-LP3-MultiRocket | UCI LP3: MultiRocket vs Phase 5 feature-based nested CV | -0.216 | [-0.362, -0.083] | 0.0004 | 0.0108 | **yes** |
| B-LP4-MiniRocket | UCI LP4: MiniRocket vs Phase 5 feature-based nested CV | -0.032 | [-0.079, +0.003] | 0.0784 | 0.6271 | no |
| B-LP4-MultiRocket | UCI LP4: MultiRocket vs Phase 5 feature-based nested CV | -0.066 | [-0.131, -0.010] | 0.0192 | 0.2496 | no |
| B-LP5-MiniRocket | UCI LP5: MiniRocket vs Phase 5 feature-based nested CV | -0.061 | [-0.115, -0.010] | 0.0148 | 0.2072 | no |
| B-LP5-MultiRocket | UCI LP5: MultiRocket vs Phase 5 feature-based nested CV | -0.058 | [-0.111, -0.009] | 0.0240 | 0.2496 | no |
| C-outcome | handover:outcome: ECE after temperature scaling vs raw (negative = better) | -0.152 | [-0.162, -0.054] | 0.0024 | 0.0408 | **yes** |
| C-grip_lost | additional_dataset_01:grip_lost: ECE after temperature scaling vs raw (negative = better) | -0.010 | [-0.022, -0.002] | 0.0220 | 0.2496 | no |
| C-protective_stop | additional_dataset_01:protective_stop: ECE after temperature scaling vs raw (negative = better) | -0.015 | [-0.018, -0.012] | 0.0004 | 0.0108 | **yes** |
| C-failure_diagnosis_unseen_settings | additional_dataset_02:failure_diagnosis_unseen_settings: ECE after temperature scaling vs raw (negative = better) | +0.082 | [-0.025, +0.162] | 0.1384 | 0.9686 | no |
| C-contact_classification | additional_dataset_03:contact_classification: ECE after temperature scaling vs raw (negative = better) | -0.069 | [-0.071, -0.067] | 0.0004 | 0.0108 | **yes** |
| C-screw_failure_diagnosis | additional_dataset_04:screw_failure_diagnosis: ECE after temperature scaling vs raw (negative = better) | -0.186 | [-0.221, -0.100] | 0.0004 | 0.0108 | **yes** |
| F-k1 | voraus-AD: 1 labelled sample(s) per class from the new settings vs frozen model | +0.082 | [+0.067, +0.095] | 0.0004 | 0.0108 | **yes** |
| F-k5 | voraus-AD: 5 labelled sample(s) per class from the new settings vs frozen model | +0.466 | [+0.440, +0.480] | 0.0004 | 0.0108 | **yes** |
| G-task2 | ME-AD task 2: frozen detector re-standardised with 10 healthy new-operation cycles vs unchanged (ROC-AUC) | +0.975 | [+0.941, +0.997] | 0.0004 | 0.0108 | **yes** |
| G-task4 | ME-AD task 4: frozen detector re-standardised with 10 healthy new-operation cycles vs unchanged (ROC-AUC) | +0.104 | [-0.045, +0.255] | 0.1764 | 1.0000 | no |
| G-task5 | ME-AD task 5: frozen detector re-standardised with 10 healthy new-operation cycles vs unchanged (ROC-AUC) | +0.358 | [+0.181, +0.531] | 0.0008 | 0.0144 | **yes** |
| G-task6 | ME-AD task 6: frozen detector re-standardised with 10 healthy new-operation cycles vs unchanged (ROC-AUC) | +0.599 | [+0.472, +0.721] | 0.0004 | 0.0108 | **yes** |

**11 of 27 tests are significant after correction.**

## 4. Claims corrected by the statistics

| Earlier wording (Phase 11) | Corrected wording |
|---|---|
| Raw-signal models "significantly worse on four of five tasks" | No task improved; after Holm correction only LP3 with MultiRocket is significantly worse (−0.216). The conclusion is no evidence of benefit, not that features are generally superior |
| CORAL helps with zero labels (0.134 → 0.237) | The point estimate improves (p = 0.020), but the gain is **not significant** after correction |
| Kinova → HSR, 8 trials, per-robot scaling: 0.457 | The gain over zero labels (+0.087) is **not significant** after correction |
| Temperature scaling reduces ECE for 5 of 6 models | 5 of 6 point estimates improve; **4 of 6 are significant** (grip lost is not, and voraus-AD gets worse) |

These corrections were applied to the research report, the B.Tech report, the viva addendum, the presentation notes, slide 17 and the README.

## 5. Claims that survive

- HSR → Kinova: 32 labelled Kinova trials give +0.358 macro F1 (p_Holm = 0.011), and the remaining gap to the within-Kinova model is not significant.
- Calibration significantly improves Handover, UR3 protective stop, KUKA and AURSAD.
- voraus-AD: 10 and 50 labelled samples from the new settings give +0.082 and +0.466.
- ME-AD: re-standardising with 10 healthy cycles significantly improves tasks 2, 5 and 6 (+0.975, +0.358, +0.599); task 4 (+0.104) is not significant.

## 6. How to use the paper

1. Upload the `paper/` folder to Overleaf. Overleaf provides `IEEEtran.cls`, so the official IEEE layout is used automatically.
2. Replace "Author Name / Department, College" with your details.
3. If the target venue has a page limit, move Table 7 (all 27 tests) to supplementary material.
4. After any re-run, regenerate the tables with `python paper/build_tables.py` before recompiling.
