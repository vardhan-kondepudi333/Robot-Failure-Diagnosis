"""Recalculate the severity index from raw records and test what the data supports.

Statistical tests on LP3 use one value per overlap group (the group mean), because
records in a group share sensor samples and are not independent.

Run:  python -m severity_estimation.severity_reanalysis
"""
from __future__ import annotations

import itertools
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from preprocessing.phase5_dataset import NORMAL_LABEL, ROOT, TASKS, load_task
from severity_estimation.severity_index import ExperimentalAbnormalitySeverityIndex, PhysicalSeverityIndex

ARTIFACTS = ROOT / 'reports' / 'phase5_artifacts'
LP3_ORDER = ['ok', 'slightly_moved', 'moved', 'lost']
SEED = 42
N_BOOT = 5000
N_PERM = 20000


def all_records() -> pd.DataFrame:
    index = ExperimentalAbnormalitySeverityIndex()
    legacy = PhysicalSeverityIndex()
    frames = []
    for task in TASKS:
        d = load_task(task)
        c = index.components(d.matrices)
        c.insert(0, 'task', task)
        c.insert(1, 'record_id', d.record_ids)
        c.insert(2, 'overlap_group', d.overlap_groups)
        c.insert(3, 'label', d.labels)
        c['severity_index'] = index.score(d.matrices)
        c['legacy_tier'] = [legacy.compute_severity(m)['severity_tier'].split(':')[0] for m in d.matrices]
        frames.append(c)
    return pd.concat(frames, ignore_index=True)


def class_statistics(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for (task, label), part in df.groupby(['task', 'label']):
        groups = [g.severity_index.to_numpy() for _, g in part.groupby('overlap_group')]
        means, medians = [], []
        for _ in range(N_BOOT):
            sample = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            means.append(sample.mean()); medians.append(np.median(sample))
        s = part.severity_index
        rows.append({
            'task': task, 'label': label, 'records': len(part), 'independent_groups': len(groups),
            'mean': s.mean(), 'sd': s.std(ddof=1), 'median': s.median(), 'q1': s.quantile(.25), 'q3': s.quantile(.75),
            'iqr': s.quantile(.75) - s.quantile(.25), 'min': s.min(), 'max': s.max(),
            'mean_ci95_low': np.percentile(means, 2.5), 'mean_ci95_high': np.percentile(means, 97.5),
            'median_ci95_low': np.percentile(medians, 2.5), 'median_ci95_high': np.percentile(medians, 97.5),
            'mean_force_term': part.force_term.mean(), 'mean_squared_force_term': part.squared_force_term.mean(),
            'mean_torque_term': part.torque_term.mean(), 'mean_peak_force_counts': part.peak_force_counts.mean(),
            'mean_peak_torque_counts': part.peak_torque_counts.mean(),
        })
    return pd.DataFrame(rows)


def jonckheere(values: np.ndarray, ranks: np.ndarray) -> float:
    """Jonckheere-Terpstra J statistic for an increasing ordered alternative."""
    total = 0.0
    for a, b in itertools.combinations(sorted(set(ranks.tolist())), 2):
        x, y = values[ranks == a], values[ranks == b]
        total += (y[:, None] > x[None, :]).sum() + 0.5 * (y[:, None] == x[None, :]).sum()
    return float(total)


def cliffs_delta(x, y) -> float:
    """P(y > x) - P(y < x)."""
    x, y = np.asarray(x), np.asarray(y)
    return float(((y[:, None] > x[None, :]).sum() - (y[:, None] < x[None, :]).sum()) / (len(x) * len(y)))


def lp3_group_table(df: pd.DataFrame, column: str = 'severity_index') -> pd.DataFrame:
    lp3 = df[df.task == 'LP3']
    table = lp3.groupby('overlap_group').agg(value=(column, 'mean'), labels=('label', 'nunique'), label=('label', 'first')).reset_index()
    if (table.labels > 1).any():
        raise ValueError('An LP3 overlap group has mixed labels; group-level ordinal tests would be invalid.')
    table['rank'] = table.label.map({l: i for i, l in enumerate(LP3_ORDER)})
    return table


def ordinal_tests(df: pd.DataFrame) -> dict:
    t = lp3_group_table(df)
    v, r = t.value.to_numpy(), t['rank'].to_numpy()
    rng = np.random.default_rng(SEED)
    rho = stats.spearmanr(r, v).statistic
    tau = stats.kendalltau(r, v).statistic
    j = jonckheere(v, r)
    perm_rho, perm_j = np.empty(N_PERM), np.empty(N_PERM)
    for i in range(N_PERM):
        p = rng.permutation(r)
        perm_rho[i] = stats.rankdata(p) @ stats.rankdata(v)
        perm_j[i] = jonckheere(v, p) if i < 5000 else np.nan
    observed = stats.rankdata(r) @ stats.rankdata(v)
    boot_rho, boot_order, boot_diff = [], 0, []
    usable = 0
    for _ in range(N_BOOT):
        s = t.iloc[rng.integers(0, len(t), len(t))]
        means = s.groupby('rank').value.mean()
        if len(means) < 4:
            continue
        usable += 1
        boot_rho.append(stats.spearmanr(s['rank'], s.value).statistic)
        boot_order += int(means.is_monotonic_increasing and means.diff().dropna().gt(0).all())
        boot_diff.append(means[3] - means[2])
    means = t.groupby('rank').value.mean()
    medians = t.groupby('rank').value.median()
    displaced = t[t['rank'] > 0]
    dv, dr = displaced.value.to_numpy(), displaced['rank'].to_numpy()
    d_obs = stats.rankdata(dr) @ stats.rankdata(dv)
    d_perm = np.array([stats.rankdata(rng.permutation(dr)) @ stats.rankdata(dv) for _ in range(N_PERM)])
    return {
        'displaced_only_n_groups': int(len(displaced)),
        'displaced_only_spearman_rho': float(stats.spearmanr(dr, dv).statistic),
        'displaced_only_permutation_p_one_sided': float((1 + (d_perm >= d_obs).sum()) / (N_PERM + 1)),
        'unit_of_analysis': 'overlap group (group mean)', 'n_groups': int(len(t)),
        'groups_per_class': {l: int((t.label == l).sum()) for l in LP3_ORDER},
        'spearman_rho': float(rho), 'spearman_ci95': [float(np.percentile(boot_rho, 2.5)), float(np.percentile(boot_rho, 97.5))],
        'spearman_permutation_p_one_sided': float((1 + (perm_rho >= observed).sum()) / (N_PERM + 1)),
        'kendall_tau_b': float(tau), 'jonckheere_J': j,
        'jonckheere_permutation_p_one_sided': float((1 + (perm_j[:5000] >= j).sum()) / 5001),
        'group_means_in_order': {l: float(means[i]) for i, l in enumerate(LP3_ORDER)},
        'group_medians_in_order': {l: float(medians[i]) for i, l in enumerate(LP3_ORDER)},
        'observed_means_strictly_increasing': bool(means.diff().dropna().gt(0).all()),
        'observed_medians_strictly_increasing': bool(medians.diff().dropna().gt(0).all()),
        'bootstrap_samples_with_all_classes': usable,
        'bootstrap_probability_means_strictly_increasing': boot_order / usable,
        'lost_minus_moved_mean_difference': float(means[3] - means[2]),
        'lost_minus_moved_ci95': [float(np.percentile(boot_diff, 2.5)), float(np.percentile(boot_diff, 97.5))],
    }


def pairwise_tests(df: pd.DataFrame) -> pd.DataFrame:
    t = lp3_group_table(df)
    rows = []
    for a, b in itertools.combinations(LP3_ORDER, 2):
        x, y = t[t.label == a].value.to_numpy(), t[t.label == b].value.to_numpy()
        p = stats.mannwhitneyu(y, x, alternative='greater', method='exact' if len(set(np.r_[x, y])) == len(x) + len(y) else 'asymptotic').pvalue
        rows.append({'lower_class': a, 'higher_class': b, 'n_lower': len(x), 'n_higher': len(y),
                     'adjacent_in_order': LP3_ORDER.index(b) - LP3_ORDER.index(a) == 1, 'mann_whitney_p_one_sided': p,
                     'cliffs_delta': cliffs_delta(x, y)})
    out = pd.DataFrame(rows).sort_values('mann_whitney_p_one_sided').reset_index(drop=True)
    m = len(out)
    adjusted, running = [], 0.0
    for i, p in enumerate(out.mann_whitney_p_one_sided):
        running = max(running, min(1.0, (m - i) * p)); adjusted.append(running)
    out['holm_adjusted_p'] = adjusted
    return out


def non_monotonic_investigation(df: pd.DataFrame) -> dict:
    lp3 = df[df.task == 'LP3']
    moved, lost = lp3[lp3.label == 'moved'], lp3[lp3.label == 'lost']
    ordered = moved.sort_values('severity_index', ascending=False)
    trimmed = {f'moved_mean_without_top_{k}': float(ordered.severity_index.iloc[k:].mean()) for k in (1, 2, 3)}
    terms = ['force_term', 'squared_force_term', 'torque_term']
    return {
        'moved_records': int(len(moved)), 'lost_records': int(len(lost)),
        'moved_mean': float(moved.severity_index.mean()), 'lost_mean': float(lost.severity_index.mean()),
        'moved_median': float(moved.severity_index.median()), 'lost_median': float(lost.severity_index.median()),
        'moved_sd': float(moved.severity_index.std(ddof=1)), 'lost_sd': float(lost.severity_index.std(ddof=1)),
        'lost_values': sorted(lost.severity_index.round(4).tolist()),
        'moved_top_values': ordered.severity_index.head(4).round(4).tolist(),
        'moved_top_records': ordered.record_id.head(4).tolist(),
        'moved_records_above_lost_max': int((moved.severity_index > lost.severity_index.max()).sum()),
        **trimmed,
        'moved_term_means': {k: float(moved[k].mean()) for k in terms},
        'lost_term_means': {k: float(lost[k].mean()) for k in terms},
        'moved_term_share_of_index': {k: float(moved[k].sum() / moved.severity_index.sum()) for k in terms},
        'lost_term_share_of_index': {k: float(lost[k].sum() / lost.severity_index.sum()) for k in terms},
    }


def sensitivity(df: pd.DataFrame, draws: int = 2000) -> dict:
    """Vary weights and baselines to test whether LP3 conclusions depend on arbitrary constants."""
    rng = np.random.default_rng(SEED)
    lp3 = df[df.task == 'LP3']
    F, E, T = lp3.peak_force_counts.to_numpy(), lp3.sum_squared_force_counts2.to_numpy(), lp3.peak_torque_counts.to_numpy()
    groups = lp3.overlap_group.to_numpy(); labels = lp3.label.to_numpy()
    rhos, monotonic = [], 0
    for _ in range(draws):
        w = rng.dirichlet((1, 1, 1))
        base = np.array([60.0, 50000.0, 15.0]) * np.exp(rng.uniform(np.log(.5), np.log(2), 3))
        s = w[0] * F / base[0] + w[1] * E / base[1] + w[2] * T / base[2]
        g = pd.DataFrame({'g': groups, 's': s, 'l': labels}).groupby('g').agg(s=('s', 'mean'), l=('l', 'first'))
        r = g.l.map({l: i for i, l in enumerate(LP3_ORDER)})
        rhos.append(stats.spearmanr(r, g.s).statistic)
        monotonic += int(g.groupby(r).s.mean().diff().dropna().gt(0).all())
    return {'draws': draws, 'spearman_rho_median': float(np.median(rhos)), 'spearman_rho_p05': float(np.percentile(rhos, 5)),
            'spearman_rho_p95': float(np.percentile(rhos, 95)), 'fraction_draws_means_strictly_increasing': monotonic / draws}


def cross_task(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task in TASKS:
        part = df[df.task == task]
        normal = part.label == NORMAL_LABEL[task]
        n, f = part[normal].severity_index, part[~normal].severity_index
        rows.append({
            'task': task, 'normal_records': int(normal.sum()), 'non_normal_records': int((~normal).sum()),
            'normal_median': n.median(), 'normal_q95': n.quantile(.95), 'normal_max': n.max(), 'non_normal_median': f.median(),
            'non_normal_q95': f.quantile(.95), 'auc_normal_vs_non_normal': roc_auc_score(~normal, part.severity_index),
            'share_normal_in_legacy_tier_0': float((part[normal].legacy_tier == 'Tier 0').mean()),
            'share_normal_in_legacy_tier_1_or_higher': float((part[normal].legacy_tier != 'Tier 0').mean()),
            'share_non_normal_in_legacy_tier_3': float((part[~normal].legacy_tier == 'Tier 3').mean()),
            'share_non_normal_above_normal_q95': float((f > n.quantile(.95)).mean()),
        })
    return pd.DataFrame(rows)


def tier_table(df: pd.DataFrame) -> pd.DataFrame:
    t = df.groupby(['task', 'label', 'legacy_tier']).size().rename('records').reset_index()
    t['share_of_class'] = t.records / t.groupby(['task', 'label']).records.transform('sum')
    return t


def plot(df: pd.DataFrame) -> None:
    lp3 = df[df.task == 'LP3']
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    data = [lp3[lp3.label == l].severity_index for l in LP3_ORDER]
    ax[0].boxplot(data, tick_labels=LP3_ORDER, showfliers=False)
    for i, values in enumerate(data):
        ax[0].scatter(np.full(len(values), i + 1) + np.linspace(-.08, .08, len(values)), values, s=14, alpha=.7)
    ax[0].set_ylabel('Experimental abnormality severity index'); ax[0].set_title('LP3 records by part-position class')
    tasks = list(TASKS)
    ax[1].boxplot([df[(df.task == t) & (df.label == NORMAL_LABEL[t])].severity_index for t in tasks], tick_labels=tasks, showfliers=False)
    ax[1].set_title('Normal-class index by task'); ax[1].set_ylabel('Index')
    fig.tight_layout(); fig.savefig(ROOT / 'reports' / 'figures' / 'phase5_severity_reanalysis.png', dpi=160); plt.close(fig)


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    df = all_records()
    df.to_csv(ARTIFACTS / 'severity_records.csv', index=False)
    class_statistics(df).to_csv(ARTIFACTS / 'severity_class_statistics.csv', index=False)
    pairwise_tests(df).to_csv(ARTIFACTS / 'severity_lp3_pairwise_tests.csv', index=False)
    cross_task(df).to_csv(ARTIFACTS / 'severity_cross_task_stability.csv', index=False)
    tier_table(df).to_csv(ARTIFACTS / 'severity_legacy_tier_distribution.csv', index=False)
    result = {'ordinal_tests': ordinal_tests(df), 'lost_vs_moved': non_monotonic_investigation(df), 'constant_sensitivity': sensitivity(df)}
    (ARTIFACTS / 'severity_lp3_analysis.json').write_text(json.dumps(result, indent=2))
    plot(df)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
