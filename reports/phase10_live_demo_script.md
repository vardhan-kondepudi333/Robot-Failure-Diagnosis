# Live Demonstration Script (5–7 minutes)

All inputs below are real records that ship with the project: demonstration samples from the training/validation partitions, or CSV files in `reports/phase10_tools/browser_fixtures/`. The expected outputs are the ones the frozen models produced in Phase 10 testing (Linux). **Say clearly that a demonstration record shows how the system works; it is not evidence of accuracy.** Accuracy comes from the held-out and nested-CV results.

## Before the examiner arrives
1. Start the dashboard (`reports/phase10_windows_setup_guide.md` §5):
   ```powershell
   cd "D:\robot+execution+failures (2)"
   .\.venv\Scripts\Activate.ps1
   streamlit run dashboard\app.py
   ```
2. Open http://localhost:8501 and click through all 12 pages once, so the caches warm up and the first click is fast.
3. Stop and restart the app (`Ctrl + C`, then the same command) so the prediction history starts empty.
4. Keep the deck open on slide 14 as a backup, in case anything fails.

| Step | Time | Page | Control and selection | Expected output | What to say |
|---|---|---|---|---|---|
| 1 Open the dashboard | 0:20 | Home | Show the browser at localhost:8501 | Sidebar with 3 groups (Monitoring, Research, Data) and 12 pages; sidebar says "7 integrated datasets · 17 registered tasks" | "The dashboard runs locally on recorded data. It is not connected to a robot." |
| 2 Overview | 0:30 | System Overview | Scroll down slowly | Dataset and task counts, served models, scope statement | "Seven datasets, 17 tasks, one frozen model per task. Every model file is checked with SHA-256 before loading." |
| 3 Select a dataset | 0:25 | Dataset & Robot Selection | 1. Dataset → **UCI Robot Execution Failures**; 2. Robot platform → **Not named in documentation**; 3. Task → **LP1 - failures in approach to grasp position** | Selector 4 shows exactly one registered model; selector 5 shows the LP1 Isolation Forest | "Only registered models can be chosen. There is no hidden fallback model." |
| 4 Robot/task where available | 0:20 | Same page | Change Dataset → **Handover Failure Detection**, show Robot platform: **Toyota HSR** / **Kinova Gen3**. Then set it back to **UCI**, **LP1** | Platform list changes with the dataset | "Handover is the only dataset with two robots, which is why it supports the cross-robot test." |
| 5 Failure classification | 1:00 | Failure Classification | Input method **C. Demonstration sample** → Record **LP1_000 · normal** → **Run classification (1 observation)**. Then Record **LP1_018 · collision** → Run | LP1_000: status **NORMAL**, predicted category **normal**, confidence 1.000, anomaly score 0.5325 vs threshold 0.5435, severity 0.842. LP1_018: predicted category **collision**, confidence 1.000, anomaly score 0.645 (above the threshold, so ABNORMAL), severity 5.62 | "Confidence is uncalibrated. The severity index is experimental, UCI-only and not physical damage. These are training records, so they only show the output format." Optional: choose **A. CSV upload** and upload `wrong_count.csv` to show **UNSUPPORTED INPUT**: "Expected 15 rows x 6 channels … received 14 x 6." |
| 6 Anomaly detection | 0:40 | Anomaly Detection | Show the "Validated detectors" table. Detector → **UCI Robot Execution Failures · LP1 - Phase 5 Isolation Forest**, **C. Demonstration sample**, **LP1_018** → **Run anomaly detector** | Detector card shows threshold 0.5435 (q95 of normal scores); result **ABNORMAL** with score and threshold | "The detector learnt only normal data and flags anything different. It is strong on UCI but fails on unseen ME-AD operations (ROC-AUC 0.067–0.612), so those are not served." |
| 7 Explainability | 0:40 | Explainable AI | Dataset **UCI**, task **LP1**: show the global importance. Then Dataset → **Handover Failure Detection** | UCI importance chart; Handover permutation importance (top signal: torque magnitude 0.194) and two **NOT EVALUATED** cards | "Importance shows what the model depends on, not the physical cause. Where a method was never computed, the dashboard says NOT EVALUATED instead of inventing one." |
| 8 Model performance | 0:40 | Model Performance | Scroll to the summary table and the UCI confusion-matrix selector (**LP1**) | Macro F1 per task with 95% CIs; nested-CV confusion matrix | "Macro F1 runs from 0.300 to 0.989. Handover is 0.487 on 148 test trials. voraus-AD is reported at 0.300, not the optimistic 0.975." |
| 9 Cross-robot analysis | 0:40 | Cross-Robot Analysis | Point at the status banner and the difference table | Banner **NOT DEMONSTRATED**; differences −0.395, −0.399 (HSR→Kinova), −0.241, −0.147 (Kinova→HSR) | "All four confidence intervals are below zero, so generalisation across robots was not shown. HSR has a wrist F/T sensor; the Kinova wrench is simulated from joint torques." |
| 10 Sensor visualisation | 0:30 | Sensor Visualisation | Keep the default dataset; pick a recording; then use the normal vs abnormal comparison with one channel | Raw time-series plot; normal and abnormal overlay | "These are the actual recorded signals the features are computed from." |
| 11 Prediction history | 0:20 | Prediction History | Show the table | One row per run in this session, including the rejected upload | "Every run, even a rejected one, is logged with model ID, time and status." |
| 12 Export a report | 0:30 | Prediction History → **Export history to CSV**; then Failure Classification → **Download report (PDF)** | `prediction_history.csv` and a PDF report save | "Reports contain the input, the model, the result and the limitations, so they are auditable." |

**Total: about 6 minutes 15 seconds.** If time is short, skip steps 4 and 10.

## If something goes wrong
- A page shows a red error: refresh with F5. If it persists, switch to the deck (slide 14) and the Phase 10 screenshots in `reports/figures/phase10/validation/`.
- The port is busy: `streamlit run dashboard\app.py --server.port 8502`.
- The examiner asks for a test-set prediction: explain that the dashboard deliberately never offers test records, to protect the locked test results. Test performance is shown on Model Performance.

## Phrases to avoid during the demo
"It predicts when the robot will fail" · "live monitoring" · "health score" · "damage level" · "works on any robot".
