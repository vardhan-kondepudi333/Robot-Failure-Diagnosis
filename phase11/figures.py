"""Phase 11 figures (read-only on the result CSVs). Run: python -m phase11.figures"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / 'reports' / 'phase11_artifacts'; F = ROOT / 'reports' / 'figures' / 'phase11'
PAPER = False  # when True, figures are written without the 'Figure N.' title into paper/figures/
NAMES = {'target_only': 'Target robot only', 'pooled': 'Source + target (shared scaling)', 'pooled_target_norm': 'Source + target (per-robot scaling)', 'coral': 'CORAL-aligned source + target'}
COL = {'target_only': '#8E6CC4', 'pooled': '#D98A1C', 'pooled_target_norm': '#2E8B57', 'coral': '#2E6F95'}
plt.rcParams.update({'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .25})


def fig_adaptation():
    s = pd.read_csv(A / 'expA_handover_adaptation_summary.csv'); meta = json.loads((A / 'expA_meta.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, (d, part) in zip(axes, s.groupby('direction')):
        tgt = d.split('_to_')[1]
        for m in ('pooled', 'pooled_target_norm', 'coral', 'target_only'):
            g = part[part.method == m].sort_values('k_target')
            ax.errorbar(g.k_target, g.test_macro_f1_mean, yerr=[g.test_macro_f1_mean - g.ci95_low, g.ci95_high - g.test_macro_f1_mean], marker='o', ms=4, capsize=3, lw=1.6, color=COL[m], label=NAMES[m])
        ref = meta[f'reference_within_{tgt}']
        ax.axhline(ref, ls='--', color='#444', lw=1); ax.text(ax.get_xlim()[1] if False else g.k_target.max(), ref + .012, f'Phase 7 within-{tgt} model ({ref:.3f})', ha='right', fontsize=9)
        ax.set_title(f"{d.replace('_to_', ' → ')}"); ax.set_xlabel(f'Labelled {tgt} training trials used'); ax.set_ylabel('Test macro F1'); ax.set_ylim(0, .8)
    axes[0].legend(loc='upper left', fontsize=8.5, frameon=False)
    (fig.suptitle if not PAPER else (lambda *a, **k: None))('Figure 15. Cross-robot learning curves on the Handover test trials (mean of 10 samples, 95% bootstrap CI)', fontsize=11.5)
    fig.tight_layout(); fig.savefig((ROOT / 'paper' / 'figures' if PAPER else F) / 'fig15_cross_robot_learning_curve.png', dpi=170); plt.close(fig)


def fig_rocket():
    s = pd.read_csv(A / 'expB_uci_rocket_summary.csv')
    fig, ax = plt.subplots(figsize=(9, 4.2)); tasks = list(dict.fromkeys(s.task)); x = np.arange(len(tasks)); w = .35
    for i, (m, c) in enumerate((('MiniRocket', '#2E6F95'), ('MultiRocket', '#D98A1C'))):
        g = s[s.model == m].set_index('task').loc[tasks]
        ax.bar(x + (i - .5) * w, g.difference_vs_phase5, w, yerr=[g.difference_vs_phase5 - g.diff_ci95_low, g.diff_ci95_high - g.difference_vs_phase5], capsize=3, color=c, label=m)
    ax.axhline(0, color='#333', lw=1); ax.set_xticks(x, tasks); ax.set_ylabel('Macro F1 difference vs Phase 5 model')
    ax.set_title('Figure 16. Raw time-series models minus feature-based nested-CV models (UCI, paired 95% CI)'); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig((ROOT / 'paper' / 'figures' if PAPER else F) / 'fig16_rocket_vs_features.png', dpi=170); plt.close(fig)


def fig_calibration():
    c = pd.read_csv(A / 'expC_calibration_conformal.csv'); b = pd.read_csv(A / 'expC_reliability_bins.csv')
    short = {m: m.split(':')[1].replace('_', ' ') for m in c.model}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    x = np.arange(len(c)); w = .38
    axes[0].bar(x - w / 2, c.ece_raw, w, color='#B4432F', label='raw'); axes[0].bar(x + w / 2, c.ece_calibrated, w, color='#2E8B57', label='temperature-scaled')
    axes[0].set_xticks(x, [short[m] for m in c.model], rotation=25, ha='right'); axes[0].set_ylabel('Expected calibration error (test)'); axes[0].legend(frameon=False)
    axes[0].set_title('Calibration error before and after')
    axes[1].bar(x - w / 2, c.min_class_coverage, w, color='#8E6CC4', label='standard conformal'); axes[1].bar(x + w / 2, c.mondrian_min_class_coverage, w, color='#2E6F95', label='class-conditional (served)')
    axes[1].axhline(.9, ls='--', color='#444', lw=1); axes[1].set_xticks(x, [short[m] for m in c.model], rotation=25, ha='right'); axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel('Lowest per-class coverage (test)'); axes[1].set_title('Worst-class coverage of 90% prediction sets'); axes[1].legend(frameon=False, loc='lower left')
    (fig.suptitle if not PAPER else (lambda *a, **k: None))('Figure 17. Post-hoc calibration and conformal prediction sets for the frozen classifiers', fontsize=11.5)
    fig.tight_layout(); fig.savefig((ROOT / 'paper' / 'figures' if PAPER else F) / 'fig17_calibration_conformal.png', dpi=170); plt.close(fig)


def fig_replay():
    e = pd.read_csv(A / 'expE_ur3_replay_event_metrics.csv')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4)); tasks = ['grip_lost', 'protective_stop', 'abnormal_state']; x = np.arange(3); w = .38
    for i, (p, c) in enumerate((('val', '#9AA5B1'), ('test', '#2E6F95'))):
        g = e[e.partition == p].set_index('task').loc[tasks]
        axes[0].bar(x + (i - .5) * w, g.event_recall, w, color=c, label=p); axes[1].bar(x + (i - .5) * w, g.false_alarms_per_hour, w, color=c, label=p)
    for ax, t in zip(axes, ('Event recall', 'False alarms per hour')):
        ax.set_xticks(x, [t_.replace('_', ' ') for t_ in tasks]); ax.set_title(t)
    axes[0].set_ylim(0, 1); axes[0].legend(frameon=False)
    (fig.suptitle if not PAPER else (lambda *a, **k: None))('Figure 18. Event-level replay of recorded UR3 cycles (not live monitoring)', fontsize=11.5)
    fig.tight_layout(); fig.savefig((ROOT / 'paper' / 'figures' if PAPER else F) / 'fig18_ur3_replay_events.png', dpi=170); plt.close(fig)


def fig_fewshot():
    v = pd.read_csv(A / 'expF_voraus_fewshot_summary.csv'); g = pd.read_csv(A / 'expG_me_ad_fewshot.csv')
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]
    ax.errorbar(v.k_per_class * 10, v.macro_f1_mean, yerr=[v.macro_f1_mean - v.macro_f1_min, v.macro_f1_max - v.macro_f1_mean], marker='o', capsize=3, color='#2E6F95', lw=1.8)
    ax.axhline(0.975, ls='--', color='#444', lw=1); ax.text(48, 0.985, 'repeated-settings split (0.975, optimistic)', ha='right', fontsize=9)
    ax.set_xlabel('Labelled samples from the new settings (10 classes x k)'); ax.set_ylabel('Macro F1 on the remaining test samples'); ax.set_ylim(0, 1.05)
    ax.set_title('voraus-AD: unseen recording settings (10 seeds, min-max)')
    ax = axes[1]
    for task, c in zip(('official_task_2', 'official_task_4', 'official_task_5', 'official_task_6'), ('#2E6F95', '#D98A1C', '#2E8B57', '#8E6CC4')):
        d = g[g.task == task]
        base = d[(d.method == 'frozen') & (d.k_new_normal_cycles == 0)]
        r = pd.concat([base, d[d.method == 'renormalise']]).sort_values('k_new_normal_cycles')
        ax.plot(r.k_new_normal_cycles, r.roc_auc, marker='o', color=c, lw=1.8, label=f"task {task[-1]}")
    ax.axhline(0.5, ls=':', color='#888', lw=1); ax.set_ylim(0, 1.05)
    ax.set_xlabel('Healthy cycles of the new operation used (no fault labels)'); ax.set_ylabel('Test ROC-AUC'); ax.set_title('ME-AD: unseen operations, frozen detector + re-standardisation')
    ax.legend(frameon=False, loc='lower right')
    (fig.suptitle if not PAPER else (lambda *a, **k: None))('Figure 19. A small amount of data from the new condition fixes most of the shift failures', fontsize=11.5)
    fig.tight_layout(); fig.savefig((ROOT / 'paper' / 'figures' if PAPER else F) / 'fig19_fewshot_shift.png', dpi=170); plt.close(fig)


def main() -> None:
    global PAPER
    for PAPER in (False, True):
        (ROOT / 'paper' / 'figures' if PAPER else F).mkdir(parents=True, exist_ok=True)
        fig_adaptation(); fig_rocket(); fig_calibration(); fig_replay(); fig_fewshot()
    print('figures written to', F, 'and paper/figures')


if __name__ == '__main__':
    main()
