"""Phase 10E: compare key Phase 9 values with their source files (read-only)."""
import json, re
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; R = ROOT / 'reports'
P5, P7, P8 = R / 'phase5_artifacts', R / 'phase7_artifacts', R / 'phase8a_artifacts'
cons = pd.read_csv(R / 'phase9_consolidated_results.csv')
paper = (R / 'phase9_research_paper.md').read_text(encoding='utf-8')
m7 = pd.read_csv(P7 / 'test_metrics.csv').set_index('evaluation')
mr = pd.read_csv(P8 / 'model_results.csv').set_index('task')
an = pd.read_csv(P8 / 'anomaly_results.csv'); an = an[an.saved_primary_model.astype(bool)].set_index('task')
diff = pd.read_csv(P7 / 'cross_robot_differences.csv').set_index('experiment')
aud = json.loads((ROOT / 'data/processed/additional_dataset_04/audit.json').read_text())
rows = []
def row(metric, p9, src, source, ok=None, note=''):
    rows.append((metric, p9, src, source, ('MATCH' if ok else 'MISMATCH') if ok is not None else 'CHECK', note))
def cv(task, rt_prefix, col):
    s = cons[(cons.task == task) & cons.result_type.str.startswith(rt_prefix)]
    return float(s.iloc[0][col])
h = m7.loc['main_all_robots']
row('Handover test macro F1', f"{cv('outcome_classification [main_all_robots]','held-out test','macro_f1'):.3f}", f'{h.macro_f1:.4f}', 'phase7_artifacts/test_metrics.csv', round(h.macro_f1, 3) == 0.487)
row('Handover test accuracy', f"{cv('outcome_classification [main_all_robots]','held-out test','accuracy'):.3f}", f'{h.accuracy:.4f}', 'phase7_artifacts/test_metrics.csv', h.accuracy == 0.5)
row('Handover usable test trials', '148', str(int(h.n)), 'phase7_artifacts/test_metrics.csv', int(h.n) == 148, '151 labelled; 3 flat recordings excluded (phase7_completion_summary.md)')
row('voraus-AD repeated-settings macro F1 (optimistic, not served)', f"{cv('failure_diagnosis_known_settings','held-out test (repeated','macro_f1'):.3f}", f"{mr.loc['failure_diagnosis_known_settings','test_macro_f1']:.4f}", 'phase8a_artifacts/model_results.csv', round(mr.loc['failure_diagnosis_known_settings','test_macro_f1'], 3) == 0.975)
row('voraus-AD unseen-settings macro F1', f"{cv('failure_diagnosis_unseen_settings','held-out test (unseen','macro_f1'):.3f}", f"{mr.loc['failure_diagnosis_unseen_settings','test_macro_f1']:.4f}", 'phase8a_artifacts/model_results.csv', round(mr.loc['failure_diagnosis_unseen_settings','test_macro_f1'], 3) == 0.300)
for e, v in [('cross_HSR_to_Kinova_no_adaptation', -0.395), ('cross_HSR_to_Kinova_target_normalised', -0.399), ('cross_Kinova_to_HSR_no_adaptation', -0.241), ('cross_Kinova_to_HSR_target_normalised', -0.147)]:
    d = diff.loc[e]; row(f'Cross-robot {e} (macro F1 difference)', f'{v:.3f}', f'{d.macro_f1_difference:.4f} (CI {d.ci95_low:.3f} to {d.ci95_high:.3f})', 'phase7_artifacts/cross_robot_differences.csv', round(d.macro_f1_difference, 3) == v and d.ci95_high < 0)
row('Cross-robot generalisation demonstrated?', 'No', 'No (all four CIs below zero)', 'phase7_cross_robot_results.md', bool((diff.ci95_high < 0).all()))
served = cons[(cons.task_type == 'classification') & (cons.served == 'yes') & cons.result_type.isin(['held-out test', 'held-out test (unseen recording settings)', 'nested cross-validation'])]
lo, hi = served.macro_f1.min(), served.macro_f1.max()
row('Macro F1 range (served classifiers)', '0.300 to 0.989', f'{lo:.4f} to {hi:.4f}', 'phase9_consolidated_results.csv <- model_results.csv, nested_cv_summary.csv, test_metrics.csv', round(lo, 3) == 0.300 and round(hi, 3) == 0.989)
row('AURSAD recordings in exact duplicate pairs', '964', str(aud['recordings_in_exact_duplicate_pairs']), 'data/processed/additional_dataset_04/audit.json', aud['recordings_in_exact_duplicate_pairs'] == 964, f"{aud['duplicate_pairs_with_conflicting_labels']} conflicting pairs; 2042 -> {aud['recordings_after_duplicate_removal']}")
for t, (auc, rec) in {'official_task_1': (1.000, 1.000), 'official_task_3': (0.719, 0.020), 'official_task_7': (0.822, 0.220), 'official_task_2': (0.067, 1.000), 'official_task_4': (0.612, 0.920), 'official_task_5': (0.433, 1.000), 'official_task_6': (0.162, 1.000)}.items():
    r = an.loc[t]; row(f'ME-AD {t} Isolation Forest ROC-AUC / recall', f'{auc:.3f} / {rec:.3f}', f'{r.roc_auc:.4f} / {r.recall:.4f}', 'phase8a_artifacts/anomaly_results.csv', round(r.roc_auc, 3) == auc and round(r.recall, 3) == rec, 'seen operations, served' if t in ('official_task_1', 'official_task_3', 'official_task_7') else 'unseen operations, not served')
sev = (R / 'severity_reanalysis.md').read_text(encoding='utf-8')
row('Severity index name and scope', 'Experimental Abnormality Severity Index; UCI only; not physical damage', 'renamed "Experimental Abnormality Severity Index"; no calibration against physical damage', 'severity_reanalysis.md', 'Experimental Abnormality Severity Index' in sev and 'physical damage' in sev)
row('Paper states no failure prediction', 'diagnosis, not prognosis', 'present' if 'does not support failure prognosis' in paper else 'absent', 'phase9_research_paper.md', 'does not support failure prognosis' in paper)
print('| Metric | Phase 9 value | Source value | Source file | Status | Note |\n|---|---|---|---|---|---|')
for r in rows: print('| ' + ' | '.join(r) + ' |')
print(f"\nMATCH {sum(r[4]=='MATCH' for r in rows)} / {len(rows)}")
