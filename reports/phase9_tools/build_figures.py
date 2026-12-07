"""Phase 9 figures. Data figures read saved result files only; diagrams describe implemented code."""
import json, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path
R = Path('reports'); OUT = R/'figures'/'phase9'; OUT.mkdir(parents=True, exist_ok=True)
P5, P7, P8 = R/'phase5_artifacts', R/'phase7_artifacts', R/'phase8a_artifacts'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 220, 'savefig.bbox': 'tight'})
C = {'blue': '#2F6DB5', 'orange': '#E08A1E', 'green': '#2E9E6B', 'red': '#C8433B', 'grey': '#7A8594', 'purple': '#7F55B8', 'teal': '#2A9BA3', 'light': '#EEF2F7'}

def save(fig, n, name, source):
    fig.text(0.0, -0.02, f'Source: {source}', fontsize=7.5, color='#555', ha='left', va='top', transform=fig.transFigure)
    fig.savefig(OUT/f'fig{n:02d}_{name}.png'); plt.close(fig)

def box(ax, x, y, w, h, text, color=C['light'], edge=C['blue'], size=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.012,rounding_size=0.015', fc=color, ec=edge, lw=1.2))
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=size, fontweight='bold' if bold else 'normal', wrap=True)

def arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', color='#444', lw=1.1))

def canvas(w=11, h=6.2):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off'); return fig, ax

# 1 Overall architecture
fig, ax = canvas()
ax.set_title('Figure 1. Overall project architecture (Phases 1-8B)', loc='left', fontweight='bold')
box(ax, .02, .72, .2, .2, 'Raw public datasets\n(7 integrated)\nUCI, Handover, UR3,\nvoraus-AD, KUKA,\nAURSAD, ME-AD', '#FFF4E5', C['orange'])
box(ax, .27, .72, .2, .2, 'Dataset-specific\npreprocessing & audits\n(integrity, duplicates,\nleakage, partitions)')
box(ax, .52, .72, .2, .2, 'Dataset-specific\nfeature engineering\n(window statistics,\nper-recording summaries)')
box(ax, .77, .72, .21, .2, 'Model training & selection\n(train / validation only)\nnested CV for UCI')
box(ax, .77, .42, .21, .2, 'One-time held-out\nevaluation, leakage &\ncross-robot analysis')
box(ax, .52, .42, .2, .2, 'Frozen model bundles\n+ SHA-256 registry\n(17 registered tasks)', '#E8F5EE', C['green'])
box(ax, .27, .42, .2, .2, 'Unified prediction\ninterface (one pipeline\nper dataset-task)', '#E8F5EE', C['green'])
box(ax, .02, .42, .2, .2, 'Streamlit dashboard\n(12 pages, local,\nrecorded data only)', '#F1ECFA', C['purple'])
box(ax, .02, .08, .96, .2, 'Outputs per recorded input: failure category + uncalibrated confidence | anomaly score vs threshold | experimental severity (UCI only) |\n'
    'occlusion explanation | validation status. Not produced: future-failure prediction, remaining useful life, unified health score.', '#F7F7F7', C['grey'])
for a in [(.22, .82, .27, .82), (.47, .82, .52, .82), (.72, .82, .77, .82), (.875, .72, .875, .62), (.77, .52, .72, .52), (.52, .52, .47, .52), (.27, .52, .22, .52), (.12, .42, .12, .28)]:
    arrow(ax, *a)
save(fig, 1, 'overall_architecture', 'project code (preprocessing/, additional_datasets/, handover/, health_monitoring/, dashboard/) and phase reports')

# 2 Dataset integration architecture
fig, ax = canvas(11, 6.6)
ax.set_title('Figure 2. Dataset integration architecture: one pipeline per dataset, shared registry', loc='left', fontweight='bold')
ds = [('UCI LP1-LP5', 'preprocessing.phase5_dataset\nfeature_engineering.corrected_features'), ('Handover', 'handover.feature_extraction'),
      ('UR3 CobotOps', 'additional_datasets.ur3_cobotops'), ('voraus-AD', 'additional_datasets.voraus_ad'), ('KUKA LWR4+', 'additional_datasets.kuka_collisions'),
      ('AURSAD', 'additional_datasets.aursad'), ('ME-AD', 'additional_datasets.me_ad')]
for i, (n, m) in enumerate(ds):
    y = .84 - i * .118
    box(ax, .01, y, .15, .085, n, '#FFF4E5', C['orange'], bold=True)
    box(ax, .2, y, .3, .085, m, size=7.8)
    arrow(ax, .16, y + .042, .2, y + .042); arrow(ax, .5, y + .042, .58, .5)
box(ax, .58, .36, .18, .28, 'dataset_registry.json\n(status, platform,\nsensors, tasks, model\npaths, SHA-256,\nvalidation method)', '#E8F5EE', C['green'])
box(ax, .8, .55, .19, .15, 'RegistryPrediction-\nInterface (Phase 8A)', '#E8F5EE', C['green'])
box(ax, .8, .3, .19, .15, 'UnifiedHealthInterface\n(UCI + Handover)', '#E8F5EE', C['green'])
arrow(ax, .76, .55, .8, .62); arrow(ax, .76, .45, .8, .38)
ax.text(.58, .2, 'Rule: models are never combined across datasets; no shared feature space is assumed.', fontsize=8.5, color=C['red'])
save(fig, 2, 'dataset_integration', 'data/metadata/dataset_registry.json; health_monitoring/registry_interface.py')

# 3 Robot platforms & datasets
reg = json.load(open('data/metadata/dataset_registry.json'))['datasets']
names = {'uci_robot_execution_failures': 'UCI', 'handover_failure_detection': 'Handover', 'additional_dataset_01': 'UR3 CobotOps', 'additional_dataset_02': 'voraus-AD',
         'additional_dataset_03': 'KUKA LWR4+', 'additional_dataset_04': 'AURSAD', 'additional_dataset_05': 'ME-AD'}
obs = [reg[k]['usable_observations'] for k in names]; plat = [reg[k]['robot_platform'] for k in names]
sensors = ['wrist F/T, 15x6, counts', 'wrist wrench, variable length', 'joint current/speed, ~1 Hz', '130 controller signals, 100 Hz', 'joint torque 7x1024, 1 kHz, Nm',
           'current, TCP F/T, velocity, accel., 100 Hz', 'joint torque/vel./acc., ~281 Hz']
fig, ax = plt.subplots(figsize=(10.5, 4.6))
y = np.arange(len(names))[::-1]
ax.barh(y, obs, color=C['blue']); ax.set_xscale('log'); ax.set_yticks(y, [f'{n}\n{p}' for n, p in zip(names.values(), plat)], fontsize=8)
for yi, o, s in zip(y, obs, sensors):
    ax.text(o * 1.12, yi, f'{o:,}  |  {s}', va='center', fontsize=7.8)
ax.set_xlim(50, 4e6); ax.set_xlabel('Usable observations (log scale; unit differs: windows, trials, rows, samples, recordings or cycles)')
ax.set_title('Figure 3. Integrated datasets, robot platforms and sensor modalities', loc='left', fontweight='bold')
save(fig, 3, 'datasets_platforms', 'data/metadata/dataset_registry.json (usable_observations, robot_platform); ME-AD count is per official task')

# 4 ML workflow
fig, ax = canvas(11, 3.4)
ax.set_title('Figure 4. Machine-learning workflow applied separately to every dataset-task', loc='left', fontweight='bold')
steps = ['Raw recordings', 'Integrity &\nduplicate audit', 'Group-aware\npartitioning', 'Feature\nextraction', 'Fit on train\n(6 candidate\nfamilies)', 'Select on\nvalidation\n(macro F1)', 'Freeze bundle\n+ SHA-256', 'Single test\nevaluation', 'Explain on\nvalidation data']
for i, s in enumerate(steps):
    x = .005 + i * .111; box(ax, x, .3, .095, .42, s, size=7.8)
    if i < len(steps) - 1: arrow(ax, x + .095, .51, x + .111, .51)
ax.text(.005, .1, 'UCI uses repeated nested group-aware cross-validation instead of a fixed test split (no session identifiers, small n). Detectors are fitted on normal training data only.', fontsize=8)
save(fig, 4, 'ml_workflow', 'additional_datasets/evaluation.py; evaluation/nested_cross_validation.py; handover/model_training.py')

# 5 Preprocessing pipeline
fig, ax = canvas(11, 5.2)
ax.set_title('Figure 5. Dataset-specific preprocessing decisions (as implemented)', loc='left', fontweight='bold')
rows = [('UCI', 'Parse 15x6 windows; overlap-aware grouping (shared rows, time shifts); quarantine LP5_044/045 (conflicting labels)'),
        ('Handover', 'Stream tar archives; exclude 14 flat recordings by a label-free rule; resample wrench to 100 Hz'),
        ('UR3 CobotOps', 'Drop 54 rows with missing values; exclude temperature/time; chronological cycle blocks 60/20/20'),
        ('voraus-AD', 'Per-sample statistics of 130 signals; exclude time/action/state; hold out whole recording settings'),
        ('KUKA LWR4+', 'Hash windows (0 duplicates); file-order blocks of 50 windows; position-invariant statistics'),
        ('AURSAD', 'Remove 964 exact-duplicate recordings incl. 60 conflicting pairs; tightening phase only; drop screwdriver registers'),
        ('ME-AD', 'Trim edges, remove read errors; motor direction correction; README cycle ranges (1-20 train, 21-30 threshold)')]
for i, (n, t) in enumerate(rows):
    y = .83 - i * .125
    box(ax, .01, y, .15, .09, n, '#FFF4E5', C['orange'], bold=True); box(ax, .19, y, .8, .09, t, size=8)
save(fig, 5, 'preprocessing_pipeline', 'reports/leakage_audit.md; reports/phase8a_leakage_audit.md; reports/phase7_completion_summary.md; additional_datasets/*.py')

# 6 Feature engineering
fig, ax = canvas(11, 4.6)
ax.set_title('Figure 6. Feature engineering workflow', loc='left', fontweight='bold')
box(ax, .01, .55, .22, .3, 'UCI 15x6 window\n(uncalibrated counts)', '#FFF4E5', C['orange'])
for i, (t, d) in enumerate([('raw_90', '90 raw values'), ('statistical_90', '15 statistics x 6 channels'), ('physics_13', 'resultants, bounded fractions\n(renamed: no physical units)'), ('combined_122', '90 + 13 + 19 temporal')]):
    box(ax, .3 + i * .175, .6, .16, .22, f'{t}\n{d}', size=7.8); arrow(ax, .23, .7, .3 + i * .175, .7) if i == 0 else None
box(ax, .01, .12, .22, .3, 'Phase 7-8A signals\n(wrench, currents, torques,\ncontroller signals)', '#FFF4E5', C['orange'])
box(ax, .3, .12, .32, .3, 'Window / recording statistics:\nmean, std, min, max, RMS (+ range,\ndiff std/peak, crossing rates, slopes,\nearly/middle/late windows)', size=7.8)
box(ax, .66, .12, .33, .3, 'Exclusions fixed before modelling:\nlength-dependent integrals (Handover),\ntime/temperature (UR3), commanded values\nand registers (AURSAD), undocumented columns', size=7.8)
arrow(ax, .23, .27, .3, .27); arrow(ax, .62, .27, .66, .27)
save(fig, 6, 'feature_engineering', 'feature_engineering/corrected_features.py; reports/feature_formula_audit.md; handover/feature_extraction.py; reports/phase8a_feature_engineering.md')

# 7 Evaluation methodology
fig, ax = canvas(11, 4.8)
ax.set_title('Figure 7. Evaluation methodology by dataset', loc='left', fontweight='bold')
ev = [('UCI', 'Nested CV: 5 repeats x 5 outer folds, 3-fold inner selection, overlap groups; group bootstrap CIs'),
      ('Handover', 'Official partitions: train 327 / validation 100 / test 148 usable trials; frozen before test feature extraction'),
      ('UR3, AURSAD, KUKA', 'Group blocks 60/20/20 (cycles, 10-recording blocks, 50-window blocks); validation selection; one test run'),
      ('voraus-AD', 'Diagnosis: whole recording settings held out per class (strict); repeated settings reported only as an optimistic check'),
      ('ME-AD', 'Official task protocol; seen-operation tasks 1, 3, 7 served; unseen-operation tasks 2, 4, 5, 6 not served'),
      ('Anomaly (all)', 'Fit on normal training rows; threshold = 95th percentile of normal validation scores; detector fixed in advance')]
for i, (n, t) in enumerate(ev):
    y = .8 - i * .14
    box(ax, .01, y, .17, .1, n, '#FFF4E5', C['orange'], bold=True); box(ax, .21, y, .78, .1, t, size=8)
save(fig, 7, 'evaluation_methodology', 'reports/independent_validation_results.md; reports/phase7_handover_model_results.md; reports/phase8a_model_results.md')

# 8 Failure classification comparison (separate panels, not ranked)
cons = pd.read_csv(R/'phase9_consolidated_results.csv')
fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), gridspec_kw={'width_ratios': [5, 1.2, 6]})
ns = pd.read_csv(P5/'nested_cv_summary.csv')
a = axes[0]; x = np.arange(5)
a.bar(x, ns.pooled_f1_macro, color=C['blue'], yerr=[ns.pooled_f1_macro - ns.f1_macro_ci95_low, ns.f1_macro_ci95_high - ns.pooled_f1_macro], capsize=3, label='macro F1 (95% CI)')
a.scatter(x, ns.baseline_most_frequent_pooled_f1_macro, color=C['red'], marker='_', s=300, zorder=3, label='majority baseline')
a.set_xticks(x, ns.task); a.set_ylim(0, 1.05); a.set_ylabel('Macro F1'); a.set_title('UCI (nested CV)', fontsize=9.5); a.legend(fontsize=7, loc='lower left')
m7 = pd.read_csv(P7/'test_metrics.csv').set_index('evaluation')
a = axes[1]; r = m7.loc['main_all_robots']
a.bar([0], [r.macro_f1], color=C['orange'], yerr=[[r.macro_f1 - r.macro_f1_ci95_low], [r.macro_f1_ci95_high - r.macro_f1]], capsize=3)
a.scatter([0], [m7.loc['baseline_majority', 'macro_f1']], color=C['red'], marker='_', s=300, zorder=3)
a.set_xticks([0], ['Handover\n(test, n=148)']); a.set_ylim(0, 1.05); a.set_title('Handover (test)', fontsize=9.5)
mr = pd.read_csv(P8/'model_results.csv')
lab = {'grip_lost': 'UR3\ngrip_lost', 'protective_stop': 'UR3\nprot. stop', 'failure_diagnosis_unseen_settings': 'voraus\nunseen\nsettings', 'failure_diagnosis_known_settings': 'voraus\nknown\nsettings*',
       'contact_classification': 'KUKA\ncontact**', 'screw_failure_diagnosis': 'AURSAD\nscrew'}
a = axes[2]; x = np.arange(len(mr))
col = [C['grey'] if t.endswith('known_settings') else C['green'] for t in mr.task]
a.bar(x, mr.test_macro_f1, color=col, yerr=[mr.test_macro_f1 - mr.test_macro_f1_ci95_low, mr.test_macro_f1_ci95_high - mr.test_macro_f1], capsize=3)
a.scatter(x, mr.baseline_majority_macro_f1, color=C['red'], marker='_', s=300, zorder=3)
a.set_xticks(x, [lab[t] for t in mr.task], fontsize=7.5); a.set_ylim(0, 1.05); a.set_title('Phase 8A (held-out test)', fontsize=9.5)
fig.suptitle('Figure 8. Failure classification results, shown per dataset (not comparable across panels)', x=0.01, ha='left', fontweight='bold')
fig.text(0.5, -0.07, '* optimistic check: recording settings repeat between training and test (not served). ** probably optimistic: no session identifiers. Red bars: majority-class baseline.', ha='center', fontsize=7.8)
fig.tight_layout()
save(fig, 8, 'classification_comparison', 'reports/phase5_artifacts/nested_cv_summary.csv; reports/phase7_artifacts/test_metrics.csv; reports/phase8a_artifacts/model_results.csv')

# 9 Anomaly detection comparison
an = pd.read_csv(P8/'anomaly_results.csv')
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
short = {'additional_dataset_01': 'UR3', 'additional_dataset_02': 'voraus', 'additional_dataset_04': 'AURSAD', 'additional_dataset_05': 'ME-AD'}
an['label'] = an.apply(lambda r: f"{short[r.dataset_id]}\n{r.task.replace('official_task_', 'T').replace('anomaly_detection', 'AD').replace('abnormal_state', 'state')}", axis=1)
labels = an.label.unique(); x = np.arange(len(labels)); w = .27
for i, (d, c) in enumerate([('Isolation_Forest', C['blue']), ('One_Class_SVM', C['orange']), ('Mahalanobis', C['green'])]):
    s = an[an.detector == d].set_index('label').reindex(labels)
    axes[0].bar(x + (i - 1) * w, s.roc_auc, w, color=c, label=d.replace('_', ' ') + (' (saved)' if d == 'Isolation_Forest' else ''))
axes[0].axhline(.5, ls='--', color=C['grey'], lw=1); axes[0].set_xticks(x, labels, fontsize=7.2); axes[0].set_ylim(0, 1.08); axes[0].set_ylabel('Test ROC-AUC'); axes[0].legend(fontsize=7.5, ncol=3, loc='upper center', bbox_to_anchor=(.5, 1.12))
axes[0].set_title('ROC-AUC of every detector (dashed: chance)', fontsize=9.5, pad=34)
p5 = pd.read_csv(R/'validated_anomaly_results.csv'); p5 = p5[p5.prespecified_deployment_config.astype(bool)]
saved = an[an.saved_primary_model.astype(bool)]
pts = pd.concat([pd.DataFrame({'label': 'UCI ' + p5.task, 'fpr': p5.false_positive_rate, 'rec': p5.recall, 'kind': 'UCI (nested CV)'}),
                 pd.DataFrame({'label': saved.label.str.replace('\n', ' '), 'fpr': saved.false_positive_rate, 'rec': saved.recall,
                               'kind': np.where(saved.task.isin(['official_task_2', 'official_task_4', 'official_task_5', 'official_task_6']), 'ME-AD unseen operations (not served)', 'Phase 8A served')})])
for k, c in [('UCI (nested CV)', C['purple']), ('Phase 8A served', C['blue']), ('ME-AD unseen operations (not served)', C['red'])]:
    s = pts[pts.kind == k]; axes[1].scatter(s.fpr, s.rec, color=c, s=40, label=k)
    for (fx, ry), g in s.groupby([s.fpr.round(3), s.rec.round(3)]):
        axes[1].annotate(', '.join(g.label), (fx, ry), fontsize=6.5, xytext=(-4 if fx > .8 else 3, 3), textcoords='offset points', ha='right' if fx > .8 else 'left')
axes[1].set_xlabel('False-positive rate'); axes[1].set_ylabel('Recall'); axes[1].set_xlim(-.03, 1.08); axes[1].set_ylim(-.03, 1.08); axes[1].legend(fontsize=7.2, loc='center right')
axes[1].set_title('Saved Isolation Forest operating points', fontsize=9.5)
fig.suptitle('Figure 9. Anomaly detection results (each dataset evaluated separately)', x=0.01, ha='left', fontweight='bold'); fig.tight_layout()
save(fig, 9, 'anomaly_comparison', 'reports/phase8a_artifacts/anomaly_results.csv; reports/validated_anomaly_results.csv')

# 10 Cross-robot
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
pairs = [('within_Kinova', 'cross_HSR_to_Kinova_no_adaptation', 'cross_HSR_to_Kinova_target_normalised', 'Target: Kinova Gen3 (n=54)'),
         ('within_HSR', 'cross_Kinova_to_HSR_no_adaptation', 'cross_Kinova_to_HSR_target_normalised', 'Target: Toyota HSR (n=94)')]
for ax, (wi, c1, c2, t) in zip(axes, pairs):
    s = m7.loc[[wi, c1, c2]]
    ax.bar([0, 1, 2], s.macro_f1, color=[C['green'], C['red'], C['orange']], yerr=[s.macro_f1 - s.macro_f1_ci95_low, s.macro_f1_ci95_high - s.macro_f1], capsize=4)
    ax.set_xticks([0, 1, 2], ['trained on\ntarget robot', 'other robot,\nno adaptation', 'other robot,\ntarget-normalised']); ax.set_ylim(0, 1); ax.set_ylabel('Test macro F1'); ax.set_title(t, fontsize=9.5)
fig.suptitle('Figure 10. Cross-robot evaluation on Handover (all four transfers significantly worse; 95% CIs)', x=0.01, ha='left', fontweight='bold'); fig.tight_layout()
save(fig, 10, 'cross_robot', 'reports/phase7_artifacts/test_metrics.csv; reports/phase7_artifacts/cross_robot_differences.csv')

# 11 Cross-dataset / recording-setting
fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), gridspec_kw={'width_ratios': [1, 1.6, 1.2]})
v = mr[mr.dataset_id == 'additional_dataset_02'].set_index('task')
a = axes[0]; order = ['failure_diagnosis_known_settings', 'failure_diagnosis_unseen_settings']
a.bar([0, 1], v.loc[order, 'test_macro_f1'], color=[C['grey'], C['red']], yerr=[v.loc[order, 'test_macro_f1'] - v.loc[order, 'test_macro_f1_ci95_low'], v.loc[order, 'test_macro_f1_ci95_high'] - v.loc[order, 'test_macro_f1']], capsize=4)
a.set_xticks([0, 1], ['settings repeat\n(optimistic)', 'settings unseen\n(reported)']); a.set_ylim(0, 1.05); a.set_ylabel('Test macro F1'); a.set_title('voraus-AD recording settings', fontsize=9.5)
me = an[(an.dataset_id == 'additional_dataset_05') & an.saved_primary_model.astype(bool)].copy()
me['seen'] = ~me.task.isin(['official_task_2', 'official_task_4', 'official_task_5', 'official_task_6'])
a = axes[1]; a.bar(range(len(me)), me.roc_auc, color=[C['green'] if s else C['red'] for s in me.seen]); a.axhline(.5, ls='--', color=C['grey'])
a.set_xticks(range(len(me)), [t.replace('official_task_', 'Task ') + ('\nseen ops' if s else '\nunseen ops') for t, s in zip(me.task, me.seen)], fontsize=7.5); a.set_ylim(0, 1.05)
a.set_ylabel('Test ROC-AUC (saved Isolation Forest)'); a.set_title('ME-AD: seen vs unseen operations', fontsize=9.5)
sh = pd.read_csv(P8/'cross_dataset_channel_shift.csv'); sep = json.load(open(P8/'cross_dataset_domain_separability.json'))
a = axes[2]; a.barh(sh.channel, sh.wasserstein_in_pooled_std, color=C['teal']); a.set_xlabel('Wasserstein distance (pooled SD units)')
a.set_title(f"UR3 vs UR3e joint current\n(domain ROC-AUC {sep['domain_auc_mean']:.3f})", fontsize=9.5)
fig.suptitle('Figure 11. Generalisation across recording settings, operations and datasets', x=0.01, ha='left', fontweight='bold'); fig.tight_layout()
save(fig, 11, 'cross_dataset', 'reports/phase8a_artifacts/model_results.csv; anomaly_results.csv; cross_dataset_channel_shift.csv; cross_dataset_domain_separability.json')

# 12 XAI
fig, axes = plt.subplots(2, 4, figsize=(14, 6.4))
panels = []
for t in ['LP1', 'LP2', 'LP4', 'LP5']:
    f = pd.read_csv(P5/'explainability'/f'{t.lower()}_feature_importance.csv').nlargest(5, 'heldout_permutation_drop_in_macro_f1_mean')
    panels.append((f'UCI {t}', f.feature, f.heldout_permutation_drop_in_macro_f1_mean, f.heldout_permutation_drop_sd_across_folds))
h = pd.read_csv(P7/'validation_signal_importance.csv').nlargest(5, 'macro_f1_drop_mean'); panels.append(('Handover', h.signal, h.macro_f1_drop_mean, h.macro_f1_drop_sd))
si = pd.read_csv(P8/'explain_signal_importance.csv')
for d, t, n in [('additional_dataset_01', 'protective_stop', 'UR3 protective stop'), ('additional_dataset_02', 'failure_diagnosis_unseen_settings', 'voraus unseen settings'), ('additional_dataset_03', 'contact_classification', 'KUKA contact')]:
    s = si[(si.dataset_id == d) & (si.task == t)].nlargest(5, 'macro_f1_drop'); panels.append((n, s.signal, s.macro_f1_drop, s['sd']))
for ax, (n, names_, vals, sd) in zip(axes.ravel(), panels):
    ax.barh(list(names_)[::-1], list(vals)[::-1], xerr=list(sd)[::-1], color=C['blue'], capsize=2); ax.set_title(n, fontsize=9); ax.tick_params(labelsize=7.2)
    ax.set_xlabel('Macro F1 drop when permuted', fontsize=7.5)
fig.suptitle('Figure 12. Top-5 permutation importance (held-out folds for UCI, validation data otherwise). Dependence, not causation.', x=0.01, ha='left', fontweight='bold'); fig.tight_layout()
save(fig, 12, 'xai_importance', 'reports/phase5_artifacts/explainability/*_feature_importance.csv; reports/phase7_artifacts/validation_signal_importance.csv; reports/phase8a_artifacts/explain_signal_importance.csv')

# 13 Dashboard architecture
fig, ax = canvas(11, 5.4)
ax.set_title('Figure 13. Dashboard architecture (Phase 8B)', loc='left', fontweight='bold')
box(ax, .01, .7, .3, .22, '12 Streamlit pages\nMonitoring (6) | Research (3) | Data (3)', '#F1ECFA', C['purple'])
box(ax, .36, .7, .3, .22, 'Components\nselectors, input panel (A-D), result view,\ncharts, metric cards, report generator', '#F1ECFA', C['purple'])
box(ax, .71, .7, .28, .22, 'Exports\nCSV / TXT / PDF report (13 sections)\nsession history CSV')
box(ax, .01, .38, .23, .2, 'validation_service\nschema, order, missing,\nfile type & size', size=8)
box(ax, .26, .38, .23, .2, 'prediction_service\nmonitoring record,\nstatus vocabulary', size=8)
box(ax, .51, .38, .23, .2, 'model_service\nSHA-256 check, no\nfallback model', size=8)
box(ax, .76, .38, .23, .2, 'registry / data /\nresults services\n(read-only)', size=8)
box(ax, .01, .06, .48, .2, 'Existing project code: MultiDatasetPredictionInterface,\nUnifiedHealthInterface, dataset preprocessing modules', '#E8F5EE', C['green'])
box(ax, .51, .06, .48, .2, 'Saved artefacts: registry, frozen bundles, processed data,\nPhase 5/7/8A result files, train/val demo cache', '#E8F5EE', C['green'])
for a in [(.31, .81, .36, .81), (.66, .81, .71, .81), (.5, .7, .125, .58), (.5, .7, .375, .58), (.5, .7, .625, .58), (.5, .7, .875, .58), (.375, .38, .25, .26), (.625, .38, .75, .26)]:
    arrow(ax, *a)
save(fig, 13, 'dashboard_architecture', 'dashboard/ (app.py, navigation.py, services/, components/); reports/phase8b_dashboard_architecture.md')
print(sorted(p.name for p in OUT.iterdir()))
