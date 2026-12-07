import os
import sys
import numpy as np
import pytest

sys.path.append(os.path.abspath('.'))
from models.baseline_models import get_baseline_models
from models.model_persistence import ModelPersistence
from evaluation.metrics import compute_classification_metrics

def test_model_instantiation():
    models = get_baseline_models()
    assert len(models) == 8
    assert 'Random_Forest' in models
    assert 'Dummy_Classifier' in models

def test_model_persistence():
    persistence = ModelPersistence(base_dir='models/saved')
    bundle_path = 'models/saved/lp1_exp_c_physics_13_random_forest.joblib'
    assert os.path.exists(bundle_path)
    
    payload = persistence.load_model(bundle_path)
    assert 'model' in payload
    assert 'scaler' in payload
    assert 'feature_names' in payload
    assert len(payload['feature_names']) == 13

def test_metrics_calculation():
    y_true = ['normal', 'collision', 'normal', 'obstruction']
    y_pred = ['normal', 'collision', 'collision', 'obstruction']
    metrics = compute_classification_metrics(y_true, y_pred, labels=['normal', 'collision', 'obstruction'])
    assert metrics['accuracy'] == 0.75
    assert 'f1_macro' in metrics
    assert 'confusion_matrix' in metrics
