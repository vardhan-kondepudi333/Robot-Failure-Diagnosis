import os
import numpy as np
import pandas as pd

class DataCleaner:
    def __init__(self):
        pass
        
    def clean_dataset(self, data_dict, quarantine_conflicts=True):
        """
        Validates and cleans a parsed UCI dataset dictionary.
        Returns:
            dict with:
                'clean_features': np.ndarray (M, 90)
                'clean_matrices': np.ndarray (M, 15, 6)
                'clean_labels': list of str (length M)
                'clean_metadata': pd.DataFrame (length M)
                'quarantined_records': list of dict
                'audit_stats': dict
        """
        features = data_dict['features_flat']
        matrices = data_dict['matrices']
        labels = data_dict['labels']
        record_ids = data_dict['record_ids']
        hashes = data_dict['hashes']
        n_orig = len(labels)
        
        # 1. Missing values check
        nan_count = np.isnan(features).sum()
        inf_count = np.isinf(features).sum()
        
        # 2. Constant features check
        stds = np.std(features, axis=0)
        constant_feature_indices = np.where(stds == 0)[0].tolist()
        
        # 3. Hash grouping & conflicting label check
        df_meta = pd.DataFrame({
            'record_id': record_ids,
            'sensor_hash': hashes,
            'label': labels,
            'row_index': range(n_orig)
        })
        
        # Assign group ID
        unique_hashes = df_meta['sensor_hash'].unique()
        hash_to_grp = {h: f"GRP_{idx:03d}" for idx, h in enumerate(unique_hashes)}
        df_meta['group_id'] = df_meta['sensor_hash'].map(hash_to_grp)
        
        # Identify conflicting hashes within this dataset
        conflicting_hashes = set()
        for h, grp in df_meta.groupby('sensor_hash'):
            if grp['label'].nunique() > 1:
                conflicting_hashes.add(h)
                
        quarantined = []
        keep_mask = np.ones(n_orig, dtype=bool)
        
        if quarantine_conflicts and len(conflicting_hashes) > 0:
            for idx, r in df_meta.iterrows():
                if r['sensor_hash'] in conflicting_hashes:
                    keep_mask[idx] = False
                    quarantined.append({
                        'dataset': data_dict['dataset_name'],
                        'record_id': r['record_id'],
                        'row_index': r['row_index'],
                        'label': r['label'],
                        'sensor_hash': r['sensor_hash'],
                        'group_id': r['group_id'],
                        'reason': 'Conflicting target label on identical physical sensor matrix'
                    })
                    
        clean_features = features[keep_mask]
        clean_matrices = matrices[keep_mask]
        clean_labels = [labels[i] for i in range(n_orig) if keep_mask[i]]
        clean_meta = df_meta[keep_mask].reset_index(drop=True)
        
        audit_stats = {
            'dataset_name': data_dict['dataset_name'],
            'original_records': n_orig,
            'clean_records': len(clean_labels),
            'quarantined_records_count': len(quarantined),
            'missing_values': int(nan_count),
            'infinite_values': int(inf_count),
            'constant_features_count': len(constant_feature_indices),
            'constant_feature_indices': constant_feature_indices,
            'unique_classes': len(set(clean_labels)),
            'classes': sorted(list(set(clean_labels)))
        }
        
        return {
            'clean_features': clean_features,
            'clean_matrices': clean_matrices,
            'clean_labels': clean_labels,
            'clean_metadata': clean_meta,
            'quarantined_records': quarantined,
            'audit_stats': audit_stats
        }
