import os
import sys
import numpy as np
import pytest

sys.path.append(os.path.abspath('.'))
from preprocessing.uci_loader import load_uci_file, load_all_uci
from preprocessing.handover_loader import HandoverLoader

def test_uci_loader_lp1():
    data = load_uci_file('data/raw/UCI_Robot_Failures/lp1.data')
    assert data['n_records'] == 88
    assert data['matrices'].shape == (88, 15, 6)
    assert data['features_flat'].shape == (88, 90)
    assert len(data['labels']) == 88
    assert len(data['hashes']) == 88
    assert len(set(data['labels'])) == 4

def test_uci_loader_all():
    all_data = load_all_uci('data/raw/UCI_Robot_Failures')
    expected_counts = {'LP1': 88, 'LP2': 47, 'LP3': 47, 'LP4': 117, 'LP5': 164}
    for k, cnt in expected_counts.items():
        assert k in all_data
        assert all_data[k]['n_records'] == cnt
        assert all_data[k]['features_flat'].shape == (cnt, 90)

def test_handover_loader_metadata():
    loader = HandoverLoader(root_dir='.')
    meta = loader.load_metadata()
    assert 'class_names' in meta
    assert 'wrench_stats' in meta
    assert 'Toyota HSR' in meta['wrench_stats']
    assert 'Kinova Gen3' in meta['wrench_stats']

def test_handover_loader_labels():
    loader = HandoverLoader(root_dir='.')
    val_labels = loader.load_split_labels('val')
    test_labels = loader.load_split_labels('test')
    assert len(val_labels) == 101
    assert len(test_labels) == 151
