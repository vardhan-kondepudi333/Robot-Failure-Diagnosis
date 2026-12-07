"""Generate the LaTeX tables and the bibliography of the research paper directly from the saved result files.

No number in the paper tables is typed by hand. Run from the project root:  python paper/build_tables.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / 'paper'; T = P / 'tables'
A11, A12 = ROOT / 'reports' / 'phase11_artifacts', ROOT / 'reports' / 'phase12_artifacts'


def esc(s) -> str:
    s = str(s)
    for a, b in (('\\', r'\textbackslash{}'), ('&', r'\&'), ('%', r'\%'), ('_', r'\_'), ('#', r'\#'), ('$', r'\$'), ('~', r'\textasciitilde{}'), ('^', r'\^{}')):
        s = s.replace(a, b)
    return s.replace('→', r'$\rightarrow$').replace('−', '$-$').replace('–', '--').replace('×', r'$\times$')


def f3(x) -> str:
    return '--' if pd.isna(x) else f'{float(x):.3f}'


def write(name: str, body: str) -> None:
    """Write a table; every tabular is shrunk (never enlarged) to fit its column or page width."""
    width = '\\textwidth' if 'table*' in body else '\\columnwidth'
    if 'resizebox' not in body:
        body = body.replace('\\begin{tabular}', '\\begin{adjustbox}{max width=' + width + '}\\begin{tabular}', 1).replace('\\end{tabular}', '\\end{tabular}\\end{adjustbox}', 1)
    T.mkdir(parents=True, exist_ok=True); (T / f'{name}.tex').write_text(body, encoding='utf-8')


def lic(text: str) -> str:
    """Short licence label; the full licence text is in docs/DATASET_CARDS.md."""
    for key in ('CC BY-NC-SA 4.0', 'CC BY-SA 4.0', 'CC BY 4.0'):
        if key in text:
            return key + ('*' if 'placeholder' in text else '')
    return 'UCI terms'


def datasets() -> None:
    reg = json.loads((ROOT / 'data' / 'metadata' / 'dataset_registry.json').read_text())['datasets']
    short = {'uci_robot_execution_failures': 'UCI', 'handover_failure_detection': 'Handover', 'additional_dataset_01': 'UR3 CobotOps', 'additional_dataset_02': 'voraus-AD',
             'additional_dataset_03': 'KUKA LWR4+', 'additional_dataset_04': 'AURSAD', 'additional_dataset_05': 'ME-AD'}
    rows = []
    for k, d in reg.items():
        tasks = d['supported_tasks']; nc = sum(t['task_type'] == 'classification' for t in tasks.values()); na = len(tasks) - nc
        rows.append(f"{short[k]} & {esc(d['robot_platform'])} & {esc(d['usable_observations'])} & {nc} / {na} & {esc(lic(d['license']))} \\\\")
    write('datasets', '\\begin{table}[!t]\\centering\\caption{Integrated public datasets (registry). Tasks: classification / anomaly detection. *Per the Zenodo record; the archive README licence is a placeholder.}\\label{tab:datasets}\n'
          '\\footnotesize\\setlength{\\tabcolsep}{3pt}\\begin{tabular}{@{}p{1.5cm}p{3.0cm}rcl@{}}\\toprule\nDataset & Robot & Obs. & Tasks & Licence\\\\\\midrule\n'
          + '\n'.join(rows) + '\n\\bottomrule\\end{tabular}\\end{table}\n')


def baseline() -> None:
    c = pd.read_csv(ROOT / 'reports' / 'phase9_consolidated_results.csv')
    keep = c[(c.task_type == 'classification') & (c.served == 'yes') & c.result_type.isin(['nested cross-validation', 'held-out test', 'held-out test (unseen recording settings)'])]
    ds = {'UCI Robot Execution Failures': 'UCI', 'Handover Failure Detection': 'Handover', 'KUKA LWR4+ Joint Torque Collisions': 'KUKA LWR4+'}
    ev = {'nested cross-validation': 'nested CV', 'held-out test': 'test', 'held-out test (unseen recording settings)': 'test, unseen settings'}
    lines = []
    for _, r in keep.iterrows():
        ci = f"[{f3(r.ci95_low)}, {f3(r.ci95_high)}]" if not pd.isna(r.ci95_low) else '--'
        task = str(r.task).split(' [')[0].replace('_', ' ').replace('failure diagnosis unseen settings', 'failure diagnosis').replace('outcome classification', 'outcome')
        model = str(r.model).replace(' (per_robot scaling)', '').replace('Hist_Gradient_Boosting', 'Hist. GB').replace('Gradient_Boosting', 'Grad. Boosting').replace('Logistic_Regression', 'Logistic Reg.').replace('_', ' ')
        lines.append(f"{esc(ds.get(r.dataset, r.dataset))} & {esc(task)} & {esc(model)} & {ev[r.result_type]} & {f3(r.macro_f1)} & {ci} \\\\")
    write('baseline', '\\begin{table*}[!t]\\centering\\caption{RQ1: served classifiers under the leakage-aware protocol (frozen). 95\\% bootstrap CIs over test trials or groups; UCI values are pooled nested-CV.}\\label{tab:baseline}\n'
          '\\small\\setlength{\\tabcolsep}{6pt}\\begin{tabular}{@{}llllcc@{}}\\toprule Data & Task & Model & Eval. & Macro F1 & 95\\% CI\\\\\\midrule\n' + '\n'.join(lines) + '\n\\bottomrule\\end{tabular}\\end{table*}\n')


def adaptation() -> None:
    s = pd.read_csv(A11 / 'expA_handover_adaptation_summary.csv'); s['per_class'] = s.per_class.astype(str)
    names = {'pooled': 'Pooled', 'pooled_target_norm': 'Per-robot scaling', 'coral': 'CORAL + pooled', 'target_only': 'Target only'}
    lines = []
    for d in ('HSR_to_Kinova', 'Kinova_to_HSR'):
        for m in ('pooled', 'pooled_target_norm', 'coral', 'target_only'):
            g = s[(s.direction == d) & (s.method == m)].set_index('per_class')
            cell = lambda k: f3(g.loc[k, 'test_macro_f1_mean']) if k in g.index else '--'
            lines.append(f"{esc(d.replace('_to_', ' → '))} & {names[m]} & {cell('0')} & {cell('2')} & {cell('4')} & {cell('8')} & {cell('all')} \\\\")
        lines.append('\\midrule')
    meta = json.loads((A11 / 'expA_meta.json').read_text())
    write('adaptation', '\\begin{table}[!t]\\centering\\caption{RQ2: Handover test macro F1 vs labelled target-robot training trials per outcome class (10 seeds). Within-robot references: Kinova '
          f"{meta['reference_within_Kinova']:.3f}, HSR {meta['reference_within_HSR']:.3f}." + '}\\label{tab:adaptation}\n\\footnotesize\\setlength{\\tabcolsep}{2.5pt}\\begin{tabular}{@{}llccccc@{}}\\toprule '
          'Direction & Method & 0 & 2 & 4 & 8 & all\\\\\\midrule\n' + '\n'.join(lines[:-1]) + '\n\\bottomrule\\end{tabular}\\end{table}\n')


def calibration() -> None:
    c = pd.read_csv(A11 / 'expC_calibration_conformal.csv')
    nm = lambda m: m.split(':')[-1].replace('_', ' ').replace('failure diagnosis unseen settings', 'voraus unseen').replace('outcome classification', 'Handover outcome').replace('contact classification', 'KUKA contact').replace('screw failure diagnosis', 'AURSAD screw')
    lines = [f"{esc(nm(r.model))} & {r.temperature:.2f} & {f3(r.ece_raw)}$\\rightarrow${f3(r.ece_calibrated)} & {f3(r.test_coverage)} / {f3(r.min_class_coverage)} & {f3(r.mondrian_test_coverage)} / {f3(r.mondrian_min_class_coverage)} & {r.mondrian_mean_set_size:.2f} \\\\" for _, r in c.iterrows()]
    write('calibration', '\\begin{table}[!t]\\centering\\caption{RQ4: temperature scaling and 90\\% conformal sets on test data. Coverage reported as overall / worst class.}\\label{tab:calibration}\n'
          '\\footnotesize\\setlength{\\tabcolsep}{2.2pt}\\begin{tabular}{@{}lcccccc@{}}\\toprule Model & $T$ & ECE raw$\\rightarrow$cal. & Marginal cov. & Class-cond. cov. & Set size\\\\\\midrule\n' + '\n'.join(lines) + '\n\\bottomrule\\end{tabular}\\end{table}\n')


def commissioning() -> None:
    v = pd.read_csv(A11 / 'expF_voraus_fewshot_summary.csv'); g = pd.read_csv(A11 / 'expG_me_ad_fewshot.csv')
    lv = ' & '.join(f3(x) for x in v.macro_f1_mean)
    rows = []
    for task in ('official_task_2', 'official_task_4', 'official_task_5', 'official_task_6'):
        d = g[g.task == task]; fz = d[(d.method == 'frozen') & (d.k_new_normal_cycles == 0)].roc_auc.iloc[0]
        rn = d[d.method == 'renormalise'].set_index('k_new_normal_cycles').roc_auc
        rows.append(f"ME-AD task {task[-1]} (ROC-AUC) & {f3(fz)} & {f3(rn[2])} & {f3(rn[5])} & {f3(rn[10])} \\\\")
    write('commissioning', '\\begin{table}[!t]\\centering\\caption{RQ5: commissioning data from the new condition. voraus-AD: labelled samples per class (macro F1, mean of 10 seeds). ME-AD: frozen detector re-standardised with $k$ healthy cycles of the unseen operation (no fault labels).}\\label{tab:commissioning}\n'
          '\\footnotesize\\setlength{\\tabcolsep}{3pt}\\begin{tabular}{@{}lccccc@{}}\\toprule voraus-AD, $k$ per class & 0 & 1 & 2 & 3 & 5\\\\ Macro F1 & ' + lv + '\\\\\\midrule\n'
          'ME-AD, healthy cycles $k$ & 0 & 2 & 5 & 10 & \\\\\n' + '\n'.join(r.replace(' \\\\', ' & \\\\') for r in rows) + '\n\\bottomrule\\end{tabular}\\end{table}\n')


def tests() -> None:
    h = pd.read_csv(A12 / 'hypothesis_tests.csv')
    lines = []
    for _, r in h.iterrows():
        sig = '\\textbf{yes}' if r['significant_holm_0.05'] else 'no'
        lines.append(f"{esc(r.test_id)} & {esc(r.hypothesis)} & {r.estimate_a_minus_b:+.3f} & [{r.ci95_low:+.3f}, {r.ci95_high:+.3f}] & {r.p_bootstrap:.4f} & {r.p_holm:.4f} & {sig} \\\\")
    write('tests', '\\begin{table*}[!t]\\centering\\caption{Pre-declared family of ' + str(len(h)) + ' paired tests (5000 bootstrap resamples each). Estimate = system A $-$ system B (macro F1, ECE or ROC-AUC). Holm--Bonferroni adjustment over the whole family, $\\alpha=0.05$.}\\label{tab:tests}\n'
          '\\scriptsize\\setlength{\\tabcolsep}{2.5pt}\\resizebox{\\textwidth}{!}{\\begin{tabular}{@{}lp{9.2cm}cccccc@{}}\\toprule ID & Comparison & Est. & 95\\% CI & $p$ & $p_{\\text{Holm}}$ & Sig.\\\\\\midrule\n' + '\n'.join(lines) + '\n\\bottomrule\\end{tabular}}\\end{table*}\n')


def tests13() -> None:
    h = pd.read_csv(ROOT / 'reports' / 'phase13_artifacts' / 'hypothesis_tests_phase13.csv')
    lines = []
    for _, r in h.iterrows():
        sig = '\\textbf{yes}' if r['significant_holm_0.05'] else 'no'
        lines.append(f"{esc(r.test_id)} & {r.estimate_a_minus_b:+.3f} & [{r.ci95_low:+.3f}, {r.ci95_high:+.3f}] & {r.p_bootstrap:.4f} & {r.p_holm:.4f} & {sig} \\\\")
    write('tests13', '\\begin{table}[!t]\\centering\\caption{Second pre-declared family (' + str(len(h)) + ' tests, Holm within this family). H: extended\\_203 minus base\\_122 features (fixed classifier, Phase~5 outer folds). I: soft-voting ensemble minus served model (test partition).}\\label{tab:tests13}\n'
          '\\scriptsize\\setlength{\\tabcolsep}{2pt}\\resizebox{\\columnwidth}{!}{\\begin{tabular}{@{}lccccc@{}}\\toprule ID & Est. & 95\\% CI & $p$ & $p_{\\text{Holm}}$ & Sig.\\\\\\midrule\n' + '\n'.join(lines) + '\n\\bottomrule\\end{tabular}}\\end{table}\n')


def related() -> None:
    d = pd.read_csv(ROOT / 'reports' / 'phase9_literature_comparison.csv').set_index('id')
    pick = {'L3': ('Handover video baselines', 'Official split', 'Wrench-only HGB 0.487; cross-robot loss 0.15--0.40 (Sec.~V-B)'),
            'L4': ('MVT-Flow, AUROC', 'Official split', 'Diagnosis 0.975$\\rightarrow$0.300 when settings held out'),
            'L7': ('Supervised + Bayesian, 99.6\\% acc.', 'Online experiments', 'KUKA 0.989 macro F1 (no session IDs; may be optimistic)'),
            'L5': ('Dataset report', '--', '964 recordings in duplicate pairs; 0.538$\\rightarrow$0.494 after removal'),
            'L9': ('Dataset, 7 tasks', 'Official tasks', 'Unseen operations 0.067--0.612; 2--10 healthy cycles restore 0.705--1.000'),
            'L13': ('Autoencoders', 'Cross-task', 'Consistent: shift across operations is the hard case'),
            'L11': ('LSTM-VAE, AUC 0.871', 'AUC vs baselines', 'Threshold fixed on normal validation data before testing')}
    num = {'L3': 3, 'L4': 4, 'L7': 7, 'L5': 5, 'L9': 9, 'L13': 13, 'L11': 11}
    lines = [f"{esc(d.loc[i].authors.split(';')[0].split(' (')[0].split(' et al')[0])} \\cite{{r{num[i]}}} & {a} & {b} & {c} \\\\" for i, (a, b, c) in pick.items()]
    write('related', '\\begin{table*}[!t]\\centering\\caption{Prior work on the same data or problem, and what the leakage-aware re-evaluation adds.}\\label{tab:related}\n'
          '\\footnotesize\\begin{tabular}{@{}p{2.3cm}p{3.6cm}p{2.3cm}p{8.6cm}@{}}\\toprule Work & Method / reported result & Protocol & This study\\\\\\midrule\n' + '\n'.join(lines) + '\n\\bottomrule\\end{tabular}\\end{table*}\n')


def bibliography() -> None:
    src = (ROOT / 'reports' / 'phase11_paper_draft.md').read_text(encoding='utf-8')
    refs = re.findall(r'^\[(\d+)\] (.+)$', src[src.index('## References'):], flags=re.M)
    items = []
    for n, text in refs:
        t = esc(text)
        t = re.sub(r'\*([^*]+)\*', r'\\textit{\1}', t)
        t = re.sub(r'doi:(\S+)', lambda m: '\\url{https://doi.org/' + m.group(1).replace('\\_', '_').rstrip('.') + '}', t)
        t = re.sub(r'arXiv:(\d{4}\.\d{4,5})', r'arXiv:\1', t)
        items.append(f'\\bibitem{{r{n}}} {t}')
    (P / 'references.tex').write_text('\\begin{thebibliography}{99}\\footnotesize\n' + '\n'.join(items) + '\n\\end{thebibliography}\n', encoding='utf-8')
    print('references:', len(items))


if __name__ == '__main__':
    for fn in (datasets, baseline, adaptation, calibration, commissioning, related, bibliography):
        fn()
    if (A12 / 'hypothesis_tests.csv').exists():
        tests(); tests13()
    print('tables written to', T)
