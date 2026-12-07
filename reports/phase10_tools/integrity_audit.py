"""Phase 10 integrity audit: datasets, raw checksums, 17 registered models, registry consistency, feature dimensions.
Read-only. Run from the project root: python reports/phase10_tools/integrity_audit.py"""
import hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
out = {}
reg = json.loads((ROOT/'data/metadata/dataset_registry.json').read_text())
manifest = json.loads((ROOT/'data/metadata/model_manifest.json').read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
# datasets
ds_rows = []
for k, v in reg['datasets'].items():
    loc = v.get('data_location', '')
    present = all((ROOT/p.strip()).exists() for p in loc.split(',')) if loc else False
    proc = (ROOT/'data/processed'/k).exists() or (ROOT/'data/processed'/{'uci_robot_execution_failures':'uci','handover_failure_detection':'handover'}.get(k,k)).exists()
    ds_rows.append({'dataset_id': k, 'name': v['dataset_name'], 'status': v['status'], 'platform': v['robot_platform'], 'raw_location': loc, 'raw_present': present, 'processed_present': proc, 'tasks': len(v.get('supported_tasks') or {})})
out['datasets'] = ds_rows
# raw checksums
cs = json.loads((ROOT/'data/metadata/checksums.json').read_text())
items = cs.items() if isinstance(cs, dict) else [(c.get('path'), c) for c in cs]
raw = {'checked': 0, 'match': 0, 'mismatch': [], 'missing': []}
for path, info in items:
    if not isinstance(info, (dict, str)): continue
    expected = info if isinstance(info, str) else info.get('sha256')
    p = ROOT/path
    if expected is None: continue
    raw['checked'] += 1
    if not p.exists(): raw['missing'].append(path); continue
    if sha(p) == expected: raw['match'] += 1
    else: raw['mismatch'].append(path)
out['raw_checksums'] = raw
# models
import joblib
models = []
frozen = json.loads((ROOT/'models/saved/phase7/frozen_manifest.json').read_text())
for k, v in reg['datasets'].items():
    for t, s in (v.get('supported_tasks') or {}).items():
        p = ROOT/s['model_path']; exp = s.get('model_sha256') or (frozen['bundle_sha256'] if k == 'handover_failure_detection' else None)
        got = sha(p) if p.exists() else None
        b = joblib.load(p)
        if k == 'uci_robot_execution_failures': nfeat = len(b['feature_names']); kind = 'classifier + embedded Isolation Forest'
        elif k == 'handover_failure_detection': nfeat = len(b['main'].features); kind = 'classifier'
        else: nfeat = len(b['features']); kind = 'detector' if 'detector' in b else 'classifier'
        reg_feat = s.get('feature_count')
        man = [m for m in (manifest.values() if isinstance(manifest, dict) else manifest) if isinstance(m, dict) and m.get('model_path') == s['model_path']]
        models.append({'dataset': k, 'task': t, 'type': s['task_type'], 'path': s['model_path'], 'expected_sha256': (exp or '')[:16], 'actual_sha256': (got or '')[:16], 'checksum_match': got == exp, 'features_in_bundle': nfeat, 'registry_feature_count': reg_feat, 'feature_count_consistent': reg_feat in (None, nfeat), 'kind': kind})
out['models'] = models
# dashboard pages
from dashboard.navigation import SECTIONS, PAGE_COUNT
out['pages'] = [t for items in SECTIONS.values() for _, t, _, _ in items]; out['page_count'] = PAGE_COUNT
print(json.dumps(out, indent=1, default=str))
