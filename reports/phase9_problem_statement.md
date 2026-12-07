# Phase 9 Problem Statement

## Context

Industrial and collaborative robots fail in many ways: collisions, obstructions, lost or slipped parts, failed handovers, screwdriving faults, actuator degradation. Machine-learning studies of such failures usually work with one robot, one dataset, one sensor format and one failure taxonomy [Lei et al. 2020; Jardine et al. 2006]. Public robot failure and anomaly datasets now exist for several platforms and tasks [Seabra Lopes & Camarinha-Matos 1998; Thoduka et al. 2024; Brockmann et al. 2024; Leporowski et al. 2021; Zhang et al. 2021; Tyrovolas et al. 2024; ME-AD 2026], but they differ in almost every respect that matters for learning.

## Limitations of conventional robot health monitoring addressed here

| Limitation | How it appears in this project's data |
|---|---|
| Dependence on individual datasets | Each of the 7 datasets covers one robot set-up, except Handover (two robots) |
| Dataset-specific sensor formats | 15x6 wrist force/torque counts; variable-length wrench; 1 Hz joint currents; 100 Hz controller signals; 1 kHz joint torque; 281 Hz joint torque, velocity and acceleration |
| Different failure categories | Collisions/obstructions, part displacement, handover outcomes, grip loss, protective stops, pick-and-place anomalies, contact types, screwdriving faults, lubricant loss; no category is shared across robots |
| Recording-condition sensitivity | voraus-AD diagnosis falls from macro F1 0.975 (repeated settings) to 0.300 (unseen settings) |
| Class imbalance | UR3 grip-loss events 3.3% of rows; Handover success 28% of test trials; ME-AD 20 normal training cycles |
| Limited cross-platform generalisation | Handover cross-robot macro F1 drops by 0.147-0.399 |
| Sensor-domain differences | UR3 vs UR3e joint current separable with domain ROC-AUC 0.998 on normal data |
| Duplicate and overlapping records | UCI LP2 and LP3 share sensor data; AURSAD contains 964 recordings in exact duplicate pairs (60 conflicting) |
| Difficulty interpreting predictions | Tree ensembles and boosting models over 39-650 features |

## Research problem

> **How can recorded robot sensor data from heterogeneous public datasets be used to diagnose execution failures and detect anomalous executions with standard machine-learning methods, under evaluation designs that prevent data leakage, and how well do the resulting models hold up when recording conditions, operations or robot platforms change?**

The problem is deliberately framed as **diagnosis and detection on recorded executions**, not prognosis. No dataset provides pre-failure time series with run-to-failure labels, so forecasting failures or remaining useful life is outside the evidence base.

## Scope

In scope: offline classification and anomaly detection per dataset; leakage-aware validation; generalisation tests that the data permit (recording settings, operations, two robots); explanation of model dependence; an experimental abnormality index on UCI; a dataset-specific prediction interface and dashboard.

Out of scope: new learning algorithms; live hardware; failure forecasting; remaining useful life; physical damage estimation; a single model shared across datasets.

## Research objectives

Measurable objectives, evidence and status are in `reports/phase9_research_objectives.md`. Research questions and hypotheses are in `reports/phase9_research_questions.md`.
