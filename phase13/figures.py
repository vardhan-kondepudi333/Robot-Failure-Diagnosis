"""Phase 13 figures (read-only on the result CSVs). Run: python -m phase13.figures"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / 'reports' / 'phase13_artifacts'; F = ROOT / 'reports' / 'figures' / 'phase13'
PAPER = False
plt.rcParams.update({'font.size': 10.5, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .25})
FS = ['base+spectral_30', 'base+difference_18', 'base+coupling_15', 'base+shape_18', 'extended_203']
FC = ['#2E6F95', '#D98A1C', '#2E8B57', '#8E6CC4', '#B23A48']
SHORT = {'grip_lost': 'UR3 grip lost', 'protective_stop': 'UR3 protective stop', 'failure_diagnosis_known_settings': 'voraus known settings',
         'failure_diagnosis_unseen_settings': 'voraus unseen settings', 'contact_classification': 'KUKA contact', 'screw_failure_diagnosis': 'AURSAD screw'}


def _title(fig, text):
    if not PAPER:
        fig.suptitle(text, fontsize=11.5)


def _out(name):
    return (ROOT / 'paper' / 'figures' if PAPER else F) / name


def fig_features():
    s = pd.read_csv(A / 'expH_feature_family_summary.csv'); t = pd.read_csv(A / 'hypothesis_tests_phase13.csv').set_index('test_id')
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True)
    tasks = sorted(s.task.unique()); x = np.arange(len(tasks)); w = .16
    for ax, alg in zip(axes, ('RF', 'HGB')):
        g = s[s.algorithm == alg]
        for i, (fs, c) in enumerate(zip(FS, FC)):
            v = g[g.feature_set == fs].set_index('task').loc[tasks].difference_vs_base
            ax.bar(x + (i - 2) * w, v, w, color=c, label=fs.replace('base+', '+ '))
        for j, task in enumerate(tasks):
            r = t.loc[f'H-{task}-{alg}']
            ax.plot([j + 2 * w] * 2, [r.ci95_low, r.ci95_high], color='#222', lw=1.2)
            if r['significant_holm_0.05']:
                ax.text(j + 2 * w, r.ci95_high + .01, '*', ha='center', fontsize=13)
        if alg == 'HGB':
            for j in (1, 2):
                ax.text(j, .02, 'majority class only\n(min leaf 20 > folds)', ha='center', fontsize=8, color='#555')
        ax.axhline(0, color='#333', lw=1); ax.set_xticks(x, tasks); ax.set_title(f'{alg} (fixed settings)')
    axes[0].set_ylabel('Macro F1 minus base_122'); axes[0].legend(frameon=False, fontsize=8.5, ncol=2, loc='lower left')
    _title(fig, 'Figure 20. New feature families on UCI: change in pooled macro F1 vs combined_122 (black: 95% CI for extended_203; * Holm-significant)')
    fig.tight_layout(); fig.savefig(_out('fig20_feature_families.png'), dpi=170); plt.close(fig)


def fig_ensembles_robustness():
    s = pd.read_csv(A / 'expI_ensemble_summary.csv'); t = pd.read_csv(A / 'hypothesis_tests_phase13.csv').set_index('test_id')
    nz = pd.read_csv(A / 'expJ_noise_robustness.csv')
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax = axes[0]; y = np.arange(len(s))
    est = [t.loc[f'I-{k}'] for k in s.task]
    ax.errorbar([r.estimate_a_minus_b for r in est], y, xerr=[[r.estimate_a_minus_b - r.ci95_low for r in est], [r.ci95_high - r.estimate_a_minus_b for r in est]],
                fmt='o', color='#2E6F95', capsize=3)
    ax.axvline(0, color='#333', lw=1); ax.set_yticks(y, [SHORT[k] for k in s.task]); ax.set_xlabel('Ensemble minus served model (test macro F1, 95% CI)')
    ax.set_title('I. Soft-voting top-3 ensembles')
    ax = axes[1]
    for (task, g), c in zip(nz.groupby('task', sort=False), ['#2E6F95', '#D98A1C', '#2E8B57', '#8E6CC4', '#B23A48', '#555']):
        ax.plot(g.level, g.relative_retained, marker='o', color=c, label=SHORT[task])
    ax.set_xlabel('Gaussian noise (multiples of training feature std)'); ax.set_ylabel('Fraction of clean test macro F1 retained'); ax.set_ylim(0, 1.1)
    ax.set_title('J. Simulated input noise (served models, 10 seeds)'); ax.legend(frameon=False, fontsize=8.5)
    _title(fig, 'Figure 21. Ensembles give no reliable gain; robustness to input noise differs strongly between tasks')
    fig.tight_layout(); fig.savefig(_out('fig21_ensembles_robustness.png'), dpi=170); plt.close(fig)


def main() -> None:
    global PAPER
    for PAPER in (False, True):
        (ROOT / 'paper' / 'figures' if PAPER else F).mkdir(parents=True, exist_ok=True)
        fig_features(); fig_ensembles_robustness()
    print('figures written')


if __name__ == '__main__':
    main()
