import os
import sys
import numpy as np
import pytest

sys.path.append(os.path.abspath('.'))
from feature_engineering.statistical_features import extract_statistical_dataset
from feature_engineering.physics_features import extract_physics_dataset
from feature_engineering.time_series_features import extract_time_series_dataset
from feature_engineering.feature_dictionary import get_feature_dictionary

def test_feature_extraction_dimensions():
    # Synthetic (10, 15, 6) batch
    np.random.seed(42)
    dummy_mats = np.random.randn(10, 15, 6)
    
    stat_feats, stat_names = extract_statistical_dataset(dummy_mats)
    assert stat_feats.shape == (10, 90)
    assert len(stat_names) == 90
    
    phys_feats, phys_names = extract_physics_dataset(dummy_mats)
    assert phys_feats.shape == (10, 13)
    assert len(phys_names) == 13
    
    ts_feats, ts_names = extract_time_series_dataset(dummy_mats)
    assert ts_feats.shape == (10, 19)
    assert len(ts_names) == 19

def test_feature_dictionary():
    df_dict = get_feature_dictionary()
    assert len(df_dict) == 122
    assert set(df_dict['group'].unique()) == {'Statistical', 'Physics-Informed', 'Time-Series'}
    assert 'F_resultant_max' in df_dict['feature_name'].values
    assert 'Fz_rms' in df_dict['feature_name'].values
