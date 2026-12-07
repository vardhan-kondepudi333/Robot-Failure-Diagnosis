import os
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.append(os.path.abspath('.'))
from evaluation.cross_validation import LeakageFreeSplitter

def test_leakage_free_splitter():
    splitter = LeakageFreeSplitter(n_splits=5, random_state=42)
    
    for lp in ['lp1', 'lp2', 'lp3', 'lp4', 'lp5']:
        meta_path = f"data/processed/uci/{lp}/metadata.csv"
        df_meta = pd.read_csv(meta_path)
        X = np.load(f"data/processed/uci/{lp}/features_raw.npy")
        y = df_meta['label'].values
        groups = df_meta['group_id'].values
        
        for tr_idx, te_idx, meta in splitter.split(X, y, groups):
            tr_grps = set(groups[tr_idx])
            te_grps = set(groups[te_idx])
            overlap = tr_grps.intersection(te_grps)
            assert len(overlap) == 0, f"Leakage detected in {lp} fold {meta['fold']}"
            assert meta['group_overlap'] == 0
