import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

class LeakageFreeSplitter:
    def __init__(self, n_splits=5, random_state=42):
        self.n_splits = n_splits
        self.random_state = random_state
        self.splitter = StratifiedGroupKFold(
            n_splits=n_splits, 
            shuffle=True, 
            random_state=random_state
        )
        
    def split(self, X, y, groups):
        """
        Generates train/test indices with guaranteed 0 group overlap.
        Yields:
            (train_idx, test_idx, fold_metadata)
        """
        splits = list(self.splitter.split(X, y, groups))
        for fold, (tr_idx, te_idx) in enumerate(splits):
            tr_grps = set(groups[tr_idx])
            te_grps = set(groups[te_idx])
            overlap = tr_grps.intersection(te_grps)
            if len(overlap) > 0:
                raise AssertionError(f"FATAL: Group leakage detected in fold {fold}: {overlap}")
                
            fold_meta = {
                'fold': fold,
                'train_size': len(tr_idx),
                'test_size': len(te_idx),
                'train_groups': len(tr_grps),
                'test_groups': len(te_grps),
                'group_overlap': len(overlap)
            }
            yield tr_idx, te_idx, fold_meta
