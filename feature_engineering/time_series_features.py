import numpy as np

CHANNEL_NAMES = ['Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz']

def extract_time_series_features(matrix_15x6):
    """
    Extracts time-series dynamics over the 15 post-failure sample steps.
    Sampling rate is ~47.6 Hz (15 steps in 315 ms, dt = 21 ms).
    Input: (15, 6)
    """
    mat = np.asarray(matrix_15x6, dtype=np.float64)
    t = np.arange(15, dtype=np.float64)
    
    feats = {}
    
    for ch_idx, ch in enumerate(CHANNEL_NAMES):
        sig = mat[:, ch_idx]
        
        # 1. Linear slope over time
        # cov(t, sig) / var(t)
        poly = np.polyfit(t, sig, 1)
        slope = float(poly[0])
        
        # 2. Early vs late ratio (mean steps 0-4 vs 10-14)
        early_mean = float(np.mean(sig[:5]))
        late_mean = float(np.mean(sig[10:]))
        early_late_diff = late_mean - early_mean
        
        # 3. Zero-crossings
        # Count real sign changes; zero-valued samples do not start or end a crossing.
        signs = np.sign(sig)
        signs = signs[signs != 0]
        zero_crossings = int(np.sum(signs[1:] != signs[:-1])) if signs.size > 1 else 0
        
        feats[f"{ch}_temporal_slope"] = slope
        feats[f"{ch}_early_late_delta"] = early_late_diff
        feats[f"{ch}_zero_crossings"] = zero_crossings
        
    # Resultant force slope
    F_res = np.sqrt(mat[:, 0]**2 + mat[:, 1]**2 + mat[:, 2]**2)
    f_res_slope = float(np.polyfit(t, F_res, 1)[0])
    feats['F_resultant_temporal_slope'] = f_res_slope
    
    return feats

def extract_time_series_dataset(matrices_nx15x6):
    n_samples = matrices_nx15x6.shape[0]
    sample_feats = extract_time_series_features(matrices_nx15x6[0])
    feat_names = list(sample_feats.keys())
    
    out_matrix = np.zeros((n_samples, len(feat_names)), dtype=np.float64)
    for i in range(n_samples):
        d = extract_time_series_features(matrices_nx15x6[i])
        out_matrix[i] = [d[k] for k in feat_names]
    return out_matrix, feat_names
