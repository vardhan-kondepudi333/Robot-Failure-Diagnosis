import os
import hashlib
import numpy as np
import pandas as pd

CHANNEL_NAMES = ['Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz']
FEATURE_COLUMNS_90 = [f"{ch}_t{t}" for t in range(1, 16) for ch in CHANNEL_NAMES]

def compute_sensor_hash(matrix):
    return hashlib.sha256(matrix.astype(np.int64).tobytes()).hexdigest()

def load_uci_file(file_path):
    """
    Parses a single UCI Robot Execution Failures ASCII file into structured arrays.
    Returns:
        dict containing:
            'matrices': np.ndarray of shape (N, 15, 6)
            'features_flat': np.ndarray of shape (N, 90)
            'labels': list of str (length N)
            'record_ids': list of str
            'hashes': list of str (length N)
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"UCI file not found: {file_path}")
        
    lp_name = os.path.basename(file_path).split('.')[0].upper()
    
    with open(file_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
        
    records = []
    i = 0
    rec_idx = 0
    while i < len(lines):
        line = lines[i]
        parts = line.split()
        if len(parts) == 1 and not parts[0].lstrip('-').isdigit():
            label = parts[0]
            i += 1
            mat = []
            for _ in range(15):
                mat.append([int(x) for x in lines[i].split()])
                i += 1
            mat_np = np.array(mat, dtype=np.int64)
            h = compute_sensor_hash(mat_np)
            records.append({
                'dataset': lp_name,
                'record_id': f"{lp_name}_{rec_idx:03d}",
                'row_index': rec_idx,
                'label': label,
                'matrix': mat_np,
                'sensor_hash': h
            })
            rec_idx += 1
        else:
            i += 1
            
    n_records = len(records)
    matrices = np.array([r['matrix'] for r in records]) # (N, 15, 6)
    features_flat = matrices.reshape(n_records, 90)     # (N, 90)
    labels = [r['label'] for r in records]
    record_ids = [r['record_id'] for r in records]
    hashes = [r['sensor_hash'] for r in records]
    
    return {
        'dataset_name': lp_name,
        'n_records': n_records,
        'matrices': matrices,
        'features_flat': features_flat,
        'labels': labels,
        'record_ids': record_ids,
        'hashes': hashes
    }

def load_all_uci(data_dir='data/raw/UCI_Robot_Failures'):
    """Loads all five LP files."""
    lp_files = ['lp1.data', 'lp2.data', 'lp3.data', 'lp4.data', 'lp5.data']
    all_data = {}
    for lp in lp_files:
        path = os.path.join(data_dir, lp)
        all_data[lp.replace('.data', '').upper()] = load_uci_file(path)
    return all_data
