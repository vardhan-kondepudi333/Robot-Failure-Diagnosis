# Phase 9 Research Gap

Each gap below compares the reviewed literature (`phase9_literature_review.md`, IDs L1-L29) with what this project actually implemented. The review covered 29 verified sources. It cannot prove that no other study has done something, so gaps are stated as "not found in the reviewed literature" rather than "never done".

## G1. Heterogeneous dataset integration

1. **Existing studies:** each dataset paper presents one platform set-up and its own benchmark [L3, L4, L5, L7, L8, L9]. Diagnosis reviews call for cross-condition transfer [L16].
2. **Limitation:** results are reported dataset by dataset, under different protocols, so evaluation practice is not compared across datasets.
3. **This project:** seven public datasets (seven named robot platforms, two of them in Handover, plus the unnamed UCI platform) are integrated through dataset-specific pipelines under one registry with checksums and a common evaluation vocabulary.
4. **Evidence:** `dataset_registry.json`; 56 of 56 raw files checksum-verified; `phase8a_completion_summary.md`.
5. **Contribution:** a reproducible, side-by-side evaluation of seven robot failure and anomaly datasets with the same validation discipline.
6. **Unresolved:** no shared representation; scores are not comparable across datasets.

## G2. Dataset-specific preprocessing

1. **Existing studies** describe their own preprocessing for one dataset.
2. **Limitation:** data-quality defects in distributed files are not always reported.
3. **This project** documents and corrects defects before modelling. LP2 and LP3 share sensor data and LP4 sits inside LP5. 964 AURSAD recordings are in exact duplicate pairs, with 60 conflicting pairs. 14 Handover recordings are flat. The ME-AD README describes 24 columns, but the files contain 36.
4. **Evidence:** `leakage_audit.md`, `phase8a_leakage_audit.md`, `phase8a_me_ad_evaluation.md`.
5. **Contribution:** documented data-quality findings for public datasets that other users can check.
6. **Unresolved:** findings have not been confirmed with the dataset authors.

## G3. Leakage-aware validation

1. **Existing studies:** the leakage and selection-bias literature [L24-L27] shows that leakage inflates results across sciences.
2. **Limitation:** the reviewed robot dataset papers do not report group- or session-aware splits for these tasks.
3. **This project** uses overlap-aware nested CV for UCI, recording-setting hold-out for voraus-AD, chronological cycle and recording blocks, deduplication before splitting, and normal-only detector training with thresholds fixed on validation data. It also reports discarded preliminary results.
4. **Evidence:** 423 of 500 exact-hash splits leaked linked records (0 under overlap groups); voraus-AD 0.975 → 0.300; AURSAD 0.538 → 0.494.
5. **Contribution:** quantified effects of leakage-aware design on robot failure diagnosis results.
6. **Unresolved:** KUKA and UCI lack session identifiers, so residual session leakage cannot be excluded.

## G4. Unseen recording-setting evaluation

1. **Existing study:** voraus-AD [L4] evaluates anomaly detection on an official split.
2. **Limitation:** the reviewed papers do not report multi-class diagnosis with whole recording settings held out.
3. **This project** holds out whole settings per class for voraus-AD diagnosis.
4. **Evidence:** macro F1 0.300 (CI 0.119-0.337) vs 0.975 when settings repeat.
5. **Contribution:** evidence that diagnosis on this dataset depends strongly on recording-session effects.
6. **Unresolved:** three anomaly types have fewer than three settings and could not be tested this way; the cause of the drop is not isolated.

## G5. Cross-robot performance degradation

1. **Existing study:** Handover [L3] contains two robots; its baselines are video-based.
2. **Limitation:** no wrench-only cross-robot transfer result was found in the reviewed sources.
3. **This project** trains on one robot and tests on the other, with and without target normalisation.
4. **Evidence:** differences -0.395, -0.399, -0.241, -0.147 macro F1, with all CIs below zero.
5. **Contribution:** a quantified negative result.
6. **Unresolved:** robot and sensing modality are confounded (Kinova wrench is simulated); only one two-robot dataset exists; no domain adaptation was tried [L28].

## G6. Failure classification limitations

1. **Existing studies** report high accuracies under their own protocols [L7, L10].
2. **Limitation:** accuracy can hide poor minority-class performance; UR3 accuracy is 0.968 while macro F1 is 0.597.
3. **This project** reports macro F1 with group-bootstrap CIs, balanced accuracy and majority baselines throughout.
4. **Evidence:** `phase9_consolidated_results.csv`.
5. **Contribution:** results that show weak tasks honestly.
6. **Unresolved:** weak tasks (UCI LP2, Handover, voraus-AD unseen, AURSAD) are not improved.

## G7. Anomaly detection reliability

1. **Existing studies** propose detectors and report AUROC [L4, L11, L13].
2. **Limitation:** operating points at a fixed threshold, and transfer to unseen operations, are reported less often. [L13] notes undetected subtle failures.
3. **This project** reports precision, recall and FPR at a pre-fixed threshold for every detector, plus ME-AD per-joint and drift controls.
4. **Evidence:** UR3 ROC-AUC 0.583; AURSAD recall 0.049; ME-AD unseen operations ROC-AUC 0.067-0.612; task 1 separation also on unrelated joints.
5. **Contribution:** evidence that ROC-AUC alone overstates detector usefulness, and that temporal confounding can mimic fault detection.
6. **Unresolved:** no temporal or deep detectors; no threshold adaptation.

## G8. Explainability

1. **Existing studies:** SHAP [L22]; robot XAI is often unevaluated [L23].
2. **Limitation:** attributions are often presented as physical explanations.
3. **This project** uses grouped permutation importance on held-out or validation data, labels it as dependence, and marks unsupported methods NOT EVALUATED.
4. **Evidence:** explainability artifacts; voraus-AD supply voltage is the top signal, which may reflect session effects.
5. **Contribution:** cautious, reproducible attribution reporting.
6. **Unresolved:** no user study; no causal validation.

## G9. Experimental severity assessment

1. **Existing studies:** none of the reviewed sources defines a validated severity scale for these datasets.
2. **Limitation:** severity labels are absent.
3. **This project** tested a heuristic index on UCI LP3 position classes and withdrew the "physical" claim.
4. **Evidence:** Spearman 0.854, but means not monotonic (bootstrap probability 0.427).
5. **Contribution:** a documented negative or partial result. It is **not** a validated severity method.
6. **Unresolved:** calibration, damage labels, other datasets.

## G10. Unified prediction architecture

1. **Existing studies:** monitoring architectures are described conceptually [L14, L15].
2. **Limitation:** few public, testable implementations serve several heterogeneous robot datasets with integrity checks.
3. **This project** built a registry-routed interface that serves 17 task models, with SHA-256 verification, schema checks, no fallback model, and a dashboard on top.
4. **Evidence:** 16 of 16 scores reproduced; 577 tests.
5. **Contribution:** an engineering contribution supporting reproducibility.
6. **Unresolved:** routing only; no live data; no learning across datasets.

## Gap statement used in the paper

> Public robot failure and anomaly datasets are evaluated one at a time, under protocols that differ and rarely control for recording-session leakage. Among the sources reviewed, no study evaluates several such datasets side by side with leakage-aware partitions, fixed-threshold anomaly operating points, and explicit tests of generalisation across recording settings, operations and robots. This project provides such an evaluation for seven datasets and reports where the standard methods fail.
