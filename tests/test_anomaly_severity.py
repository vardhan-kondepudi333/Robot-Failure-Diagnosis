import os
import sys
import numpy as np
import pytest

sys.path.append(os.path.abspath('.'))
from anomaly_detection.isolation_forest import RobotIsolationForest
from anomaly_detection.one_class_svm import RobotOneClassSVM
from severity_estimation.severity_index import PhysicalSeverityIndex

def test_anomaly_detectors():
    np.random.seed(42)
    nominal_train = np.random.randn(20, 10)
    test_mix = np.vstack([np.random.randn(5, 10), np.random.randn(5, 10) * 10]) # 5 inliers, 5 anomalies
    
    # Isolation Forest
    iso = RobotIsolationForest(contamination=0.1, random_state=42)
    iso.fit(nominal_train)
    preds_iso = iso.predict(test_mix)
    assert preds_iso.shape == (10,)
    assert set(preds_iso).issubset({0, 1})
    
    # One-Class SVM
    ocsvm = RobotOneClassSVM(nu=0.1)
    ocsvm.fit(nominal_train)
    preds_ocsvm = ocsvm.predict(test_mix)
    assert preds_ocsvm.shape == (10,)

def test_physical_severity_index():
    psi_calc = PhysicalSeverityIndex()
    # Nominal zero force matrix
    mat_zero = np.zeros((15, 6))
    res_zero = psi_calc.compute_severity(mat_zero)
    assert res_zero['psi_score'] == 0.0
    assert 'Tier 0' in res_zero['severity_tier']
    
    # Severe collision matrix (peak 2000 counts)
    mat_shock = np.zeros((15, 6))
    mat_shock[:, 2] = -2000.0
    res_shock = psi_calc.compute_severity(mat_shock)
    assert res_shock['psi_score'] > 5.0
    assert 'Tier 3' in res_shock['severity_tier']
