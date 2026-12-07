import numpy as np
import pandas as pd

def validate_feature_matrix(X, expected_dim=None, name="Features"):
    """Validates 2D feature matrix."""
    if not isinstance(X, np.ndarray):
        raise TypeError(f"{name} must be a numpy ndarray, got {type(X)}")
    if X.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {X.shape}")
    if expected_dim is not None and X.shape[1] != expected_dim:
        raise ValueError(f"{name} expected {expected_dim} columns, got {X.shape[1]}")
    if np.isnan(X).sum() > 0:
        raise ValueError(f"{name} contains NaN values!")
    if np.isinf(X).sum() > 0:
        raise ValueError(f"{name} contains Inf values!")
    return True

def validate_labels(y, n_samples=None, name="Labels"):
    """Validates target label sequence."""
    if len(y) == 0:
        raise ValueError(f"{name} is empty!")
    if n_samples is not None and len(y) != n_samples:
        raise ValueError(f"{name} length ({len(y)}) does not match sample count ({n_samples})")
    return True

def validate_split_integrity(train_groups, test_groups):
    """Ensures 0 overlap between training groups and testing groups."""
    train_set = set(train_groups)
    test_set = set(test_groups)
    overlap = train_set.intersection(test_set)
    if len(overlap) > 0:
        raise AssertionError(f"DATA LEAKAGE DETECTED! Overlapping group IDs across split: {overlap}")
    return True
