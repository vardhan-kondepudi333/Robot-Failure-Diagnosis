import numpy as np
import scipy.stats as stats

CHANNEL_NAMES = ['Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz']

def extract_channel_stats(signal_1d, prefix=""):
    """
    Extracts 15 statistical features from a 1D time-series of length 15.
    """
    s = np.asarray(signal_1d, dtype=np.float64)
    diff = np.diff(s)
    
    mean_val = float(np.mean(s))
    std_val = float(np.std(s))
    var_val = float(np.var(s))
    min_val = float(np.min(s))
    max_val = float(np.max(s))
    median_val = float(np.median(s))
    range_val = max_val - min_val
    rms_val = float(np.sqrt(np.mean(s**2)))
    p2p_val = range_val
    
    # Skewness and kurtosis
    skew_val = float(stats.skew(s)) if std_val > 1e-8 else 0.0
    kurt_val = float(stats.kurtosis(s)) if std_val > 1e-8 else 0.0
    
    energy_val = float(np.sum(s**2))
    diff_mean = float(np.mean(diff)) if len(diff) > 0 else 0.0
    diff_std = float(np.std(diff)) if len(diff) > 0 else 0.0
    max_abs = float(np.max(np.abs(s)))
    
    feats = {
        f"{prefix}_mean": mean_val,
        f"{prefix}_std": std_val,
        f"{prefix}_var": var_val,
        f"{prefix}_min": min_val,
        f"{prefix}_max": max_val,
        f"{prefix}_median": median_val,
        f"{prefix}_range": range_val,
        f"{prefix}_rms": rms_val,
        f"{prefix}_p2p": p2p_val,
        f"{prefix}_skew": skew_val,
        f"{prefix}_kurt": kurt_val,
        f"{prefix}_energy": energy_val,
        f"{prefix}_diff_mean": diff_mean,
        f"{prefix}_diff_std": diff_std,
        f"{prefix}_max_abs": max_abs
    }
    return feats

def extract_statistical_features(matrix_15x6):
    """
    Extracts 15 statistical features per channel -> 90 statistical features total.
    Input shape: (15, 6)
    """
    all_feats = {}
    for ch_idx, ch_name in enumerate(CHANNEL_NAMES):
        sig = matrix_15x6[:, ch_idx]
        ch_dict = extract_channel_stats(sig, prefix=ch_name)
        all_feats.update(ch_dict)
    return all_feats

def extract_statistical_dataset(matrices_nx15x6):
    """
    Extracts statistical features for batch of observations.
    Returns:
        np.ndarray of shape (N, 90), list of feature names (90)
    """
    n_samples = matrices_nx15x6.shape[0]
    sample_feats = extract_statistical_features(matrices_nx15x6[0])
    feat_names = list(sample_feats.keys())
    
    out_matrix = np.zeros((n_samples, len(feat_names)), dtype=np.float64)
    for i in range(n_samples):
        d = extract_statistical_features(matrices_nx15x6[i])
        out_matrix[i] = [d[k] for k in feat_names]
    return out_matrix, feat_names
