import os
import hashlib
import json
import numpy as np
import pandas as pd

def compute_sensor_hash(matrix):
    """Compute stable SHA-256 hash of (15, 6) integer matrix."""
    return hashlib.sha256(matrix.astype(np.int64).tobytes()).hexdigest()

def load_uci_raw(data_dir):
    lp_files = ['lp1.data', 'lp2.data', 'lp3.data', 'lp4.data', 'lp5.data']
    datasets = {}
    for lp in lp_files:
        path = os.path.join(data_dir, lp)
        with open(path, 'r') as f:
            lines = [l.strip() for l in f if l.strip()]
        records = []
        i = 0
        rec_idx = 0
        while i < len(lines):
            parts = lines[i].split()
            if len(parts) == 1 and not parts[0].lstrip('-').isdigit():
                label = parts[0]
                i += 1
                mat = []
                for _ in range(15):
                    mat.append([int(x) for x in lines[i].split()])
                    i += 1
                matrix_np = np.array(mat, dtype=np.int64)
                h = compute_sensor_hash(matrix_np)
                records.append({
                    'dataset': lp.replace('.data', '').upper(),
                    'record_id': f"{lp.replace('.data', '').upper()}_{rec_idx:03d}",
                    'row_index': rec_idx,
                    'label': label,
                    'sensor_hash': h,
                    'matrix': matrix_np
                })
                rec_idx += 1
            else:
                i += 1
        datasets[lp.replace('.data', '').upper()] = records
    return datasets

def run_audit_corrections():
    raw_dir = 'data/raw/UCI_Robot_Failures'
    datasets = load_uci_raw(raw_dir)
    
    # Flatten all records
    all_recs = []
    for k, v in datasets.items():
        all_recs.extend(v)
    
    df_all = pd.DataFrame(all_recs)
    
    # 1. Global hash grouping
    unique_hashes = df_all['sensor_hash'].unique()
    hash_to_group = {h: f"GRP_{idx:03d}" for idx, h in enumerate(unique_hashes)}
    df_all['group_id'] = df_all['sensor_hash'].map(hash_to_group)
    
    # 2. Duplicate analysis
    duplicate_rows = []
    for h, grp in df_all.groupby('sensor_hash'):
        if len(grp) > 1:
            duplicate_rows.append({
                'sensor_hash': h,
                'group_id': grp['group_id'].iloc[0],
                'occurrence_count': len(grp),
                'datasets_involved': '; '.join(grp['dataset'].unique()),
                'record_ids': '; '.join(grp['record_id'].tolist()),
                'labels': '; '.join(grp['label'].tolist()),
                'unique_labels_count': grp['label'].nunique(),
                'is_cross_dataset': grp['dataset'].nunique() > 1,
                'has_conflicting_labels': grp['label'].nunique() > 1
            })
            
    df_duplicates = pd.DataFrame(duplicate_rows)
    df_duplicates.to_csv('reports/duplicate_analysis.csv', index=False)
    print(f"Duplicate groups found: {len(df_duplicates)}. Saved reports/duplicate_analysis.csv")
    
    # 3. Conflicting labels analysis (within same dataset and cross-dataset)
    conflicting_rows = []
    quarantine_records = []
    
    # Check within each LP dataset first
    for lp_name, recs in datasets.items():
        df_lp = pd.DataFrame(recs)
        df_lp['group_id'] = df_lp['sensor_hash'].map(hash_to_group)
        for h, grp in df_lp.groupby('sensor_hash'):
            if grp['label'].nunique() > 1:
                conflicting_rows.append({
                    'scope': f'Within-{lp_name}',
                    'sensor_hash': h,
                    'group_id': grp['group_id'].iloc[0],
                    'record_ids': '; '.join(grp['record_id'].tolist()),
                    'labels': '; '.join(grp['label'].tolist()),
                    'issue_description': f"Identical sensor readings with divergent class labels inside {lp_name}"
                })
                for _, r in grp.iterrows():
                    quarantine_records.append({
                        'dataset': lp_name,
                        'record_id': r['record_id'],
                        'row_index': r['row_index'],
                        'label': r['label'],
                        'sensor_hash': r['sensor_hash'],
                        'group_id': r['group_id'],
                        'reason_for_quarantine': 'Conflicting target label on identical physical sensor matrix'
                    })
                    
    # Also check LP4 vs LP5 semantic re-mapping
    for h, grp in df_all.groupby('sensor_hash'):
        dsets = grp['dataset'].unique()
        if 'LP4' in dsets and 'LP5' in dsets:
            l4 = grp[grp['dataset'] == 'LP4']['label'].tolist()
            l5 = grp[grp['dataset'] == 'LP5']['label'].tolist()
            conflicting_rows.append({
                'scope': 'Cross-LP4-LP5',
                'sensor_hash': h,
                'group_id': grp['group_id'].iloc[0],
                'record_ids': '; '.join(grp['record_id'].tolist()),
                'labels': f"LP4: {l4} vs LP5: {l5}",
                'issue_description': 'LP4 coarse class decomposed into LP5 fine class'
            })
            
    df_conflicts = pd.DataFrame(conflicting_rows)
    df_conflicts.to_csv('reports/conflicting_labels.csv', index=False)
    print(f"Conflicting / re-mapped groups: {len(df_conflicts)}. Saved reports/conflicting_labels.csv")
    
    df_quarantine = pd.DataFrame(quarantine_records)
    df_quarantine.to_csv('data/quarantine/quarantine_records.csv', index=False)
    print(f"Quarantined records: {len(df_quarantine)}. Saved data/quarantine/quarantine_records.csv")

if __name__ == '__main__':
    run_audit_corrections()
