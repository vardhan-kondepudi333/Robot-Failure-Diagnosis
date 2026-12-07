"""Phase 9 consistency checks: key numbers in the Phase 9 documents vs saved result files."""
import json, re, glob, pandas as pd, numpy as np
from pathlib import Path
R = Path('reports'); P5, P7, P8 = R/'phase5_artifacts', R/'phase7_artifacts', R/'phase8a_artifacts'
docs = {p: open(p, encoding='utf-8').read() for p in sorted(glob.glob('reports/phase9_*.md'))}
alltext = '\n'.join(docs.values())
checks = []
def chk(name, value, digits=3):
    s = f'{value:.{digits}f}'
    found = [Path(p).name for p, t in docs.items() if s in t]
    checks.append({'check': name, 'source_value': s, 'documents_containing_value': len(found), 'status': 'PASS' if found else 'NOT QUOTED'})
ns = pd.read_csv(P5/'nested_cv_summary.csv').set_index('task')
for t in ns.index:
    chk(f'UCI {t} nested macro F1', ns.loc[t, 'pooled_f1_macro']); chk(f'UCI {t} CI low', ns.loc[t, 'f1_macro_ci95_low']); chk(f'UCI {t} CI high', ns.loc[t, 'f1_macro_ci95_high'])
m7 = pd.read_csv(P7/'test_metrics.csv').set_index('evaluation')
chk('Handover test macro F1', m7.loc['main_all_robots', 'macro_f1']); chk('Handover test accuracy', m7.loc['main_all_robots', 'accuracy'])
checks.append({'check': 'Handover usable test trials', 'source_value': str(int(m7.loc['main_all_robots', 'n'])), 'documents_containing_value': sum('148' in t for t in docs.values()), 'status': 'PASS' if int(m7.loc['main_all_robots','n']) == 148 else 'FAIL'})
for e in ['within_HSR', 'within_Kinova', 'cross_HSR_to_Kinova_no_adaptation', 'cross_Kinova_to_HSR_target_normalised']:
    chk(f'Handover {e} macro F1', m7.loc[e, 'macro_f1'])
for r in pd.read_csv(P7/'cross_robot_differences.csv').itertuples():
    chk(f'cross-robot diff {r.experiment}', r.macro_f1_difference)
mr = pd.read_csv(P8/'model_results.csv').set_index('task')
for t in mr.index:
    chk(f'{t} test macro F1', mr.loc[t, 'test_macro_f1']); chk(f'{t} CI low', mr.loc[t, 'test_macro_f1_ci95_low']); chk(f'{t} validation macro F1', mr.loc[t, 'val_macro_f1'])
an = pd.read_csv(P8/'anomaly_results.csv'); an = an[an.saved_primary_model]
for r in an.itertuples():
    chk(f'{r.dataset_id} {r.task} IF ROC-AUC', r.roc_auc); chk(f'{r.dataset_id} {r.task} IF recall', r.recall)
p5 = pd.read_csv(R/'validated_anomaly_results.csv'); p5 = p5[p5.prespecified_deployment_config.astype(bool)]
for r in p5.itertuples():
    chk(f'UCI {r.task} anomaly FPR', r.false_positive_rate); chk(f'UCI {r.task} anomaly ROC-AUC', r.roc_auc_mean_of_folds)
sep = json.load(open(P8/'cross_dataset_domain_separability.json')); chk('UR3/UR3e domain ROC-AUC', sep['domain_auc_mean'])
si = pd.read_csv(P8/'explain_signal_importance.csv')
for d, t in [('additional_dataset_04', 'screw_failure_diagnosis'), ('additional_dataset_02', 'failure_diagnosis_unseen_settings')]:
    top = si[(si.dataset_id == d) & (si.task == t)].nlargest(1, 'macro_f1_drop').iloc[0]; chk(f'{t} top signal {top.signal}', top.macro_f1_drop)
chk('Handover top signal T_magnitude', pd.read_csv(P7/'validation_signal_importance.csv').set_index('signal').loc['T_magnitude', 'macro_f1_drop_mean'])
tab = pd.DataFrame(checks)
# exact preserved values
pres = [('Handover macro F1 0.487', round(m7.loc['main_all_robots','macro_f1'],3) == 0.487), ('Handover accuracy 0.500', m7.loc['main_all_robots','accuracy'] == 0.5),
        ('Handover n 148', int(m7.loc['main_all_robots','n']) == 148), ('voraus unseen 0.300', round(mr.loc['failure_diagnosis_unseen_settings','test_macro_f1'],3) == 0.300)]
# citations
cited = set(re.findall(r'\[L(\d+)\]', alltext)) | set(re.findall(r'\[(\d+)(?:[,\-\]])', docs['reports/phase9_research_paper.md']))
lit = pd.read_csv(R/'phase9_literature_comparison.csv')
ref_ids = {i[1:] for i in lit.id}
missing_refs = sorted(c for c in set(re.findall(r'\[L(\d+)\]', alltext)) if c not in ref_ids)
# forbidden / unsupported phrases (outside lines that negate them)
patterns = ['novel algorithm', 'state-of-the-art', 'outperforms', 'pioneer', 'first ever', 'predicts future failure', 'physical severity index', 'remaining useful life prediction', 'cross-robot generalisation was demonstrated', 'accepted for publication']
hits = []
for p, t in docs.items():
    if p.endswith('consistency_audit.md'): continue
    for line in t.splitlines():
        low = line.lower()
        for pat in patterns:
            if pat in low and not re.search(r'\b(no|not|never|cannot|withdrawn|superseded|without|unsupported|rename|renamed|is not|does not|do not)\b', low):
                hits.append((Path(p).name, pat, line.strip()[:160]))
figs = sorted(Path('reports/figures/phase9').glob('fig*.png'))
out = {'numeric': tab, 'preserved': pres, 'missing_refs': missing_refs, 'phrase_hits': hits, 'figures': [f.name for f in figs]}
tab.to_csv('reports/phase9_consistency_checks.csv', index=False)
print(tab.status.value_counts()); print(tab[tab.status != 'PASS'].to_string()); print(pres); print('missing refs', missing_refs); print('phrase hits', hits); print(len(figs), 'figures')
