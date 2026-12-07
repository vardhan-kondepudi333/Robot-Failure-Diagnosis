import os
import io
import json
import tarfile
import numpy as np
import pandas as pd

class HandoverLoader:
    def __init__(self, root_dir='.'):
        self.root_dir = root_dir
        self.class_names_path = os.path.join(root_dir, 'class_names.json')
        self.wrench_stats_path = os.path.join(root_dir, 'wrench_stats.json')
        
    def load_metadata(self):
        class_names = {}
        if os.path.exists(self.class_names_path):
            with open(self.class_names_path, 'r') as f:
                class_names = json.load(f)
                
        wrench_stats = {}
        if os.path.exists(self.wrench_stats_path):
            with open(self.wrench_stats_path, 'r') as f:
                wrench_stats = json.load(f)
                
        return {'class_names': class_names, 'wrench_stats': wrench_stats}
        
    def load_split_labels(self, split='training'):
        tar_name = f"{split}_labels.tar.gz" if split in ['training', 'val', 'test'] else split
        tar_path = os.path.join(self.root_dir, tar_name)
        if not os.path.exists(tar_path):
            raise FileNotFoundError(f"Label archive not found: {tar_path}")
            
        labels = {}
        with tarfile.open(tar_path, 'r:*') as tar:
            for m in tar.getmembers():
                if m.name.endswith('.json'):
                    trial_id = os.path.basename(m.name).replace('.json', '')
                    f = tar.extractfile(m)
                    data = json.load(f)
                    labels[trial_id] = data
        return labels

    def load_sample_trial(self, trial_name='trial0000'):
        """Extracts sensor arrays for a trial in sample_training_set.tar.gz into memory."""
        tar_path = os.path.join(self.root_dir, 'sample_training_set.tar.gz')
        if not os.path.exists(tar_path):
            raise FileNotFoundError(f"Sample archive not found: {tar_path}")
            
        prefix = f"sample_training_set/{trial_name}"
        trial_data = {}
        with tarfile.open(tar_path, 'r:*') as tar:
            for m in tar.getmembers():
                if m.name.startswith(prefix) and not m.isdir():
                    fname = os.path.basename(m.name)
                    if fname.endswith('.npy'):
                        f = tar.extractfile(m)
                        trial_data[fname.replace('.npy', '')] = np.load(io.BytesIO(f.read()))
                    elif fname.endswith('.json'):
                        f = tar.extractfile(m)
                        trial_data[fname.replace('.json', '')] = json.load(f)
        return trial_data

    def inspect_archive_inventory(self):
        """Scans archive file sizes and presence without extracting."""
        archives = [
            'sample_training_set.tar.gz',
            'training_labels.tar.gz',
            'val_set.tar.gz',
            'val_labels.tar.gz',
            'test_set.tar.gz',
            'test_labels.tar.gz',
            'training_set.tar.gz'
        ]
        inventory = []
        for a in archives:
            path = os.path.join(self.root_dir, a)
            exists = os.path.exists(path)
            size_mb = os.path.getsize(path) / (1024 * 1024) if exists else 0.0
            inventory.append({
                'archive': a,
                'exists': exists,
                'size_mb': round(size_mb, 2),
                'status': 'Available' if exists else 'Missing'
            })
        return pd.DataFrame(inventory)
