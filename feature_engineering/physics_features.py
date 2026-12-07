import numpy as np

def extract_physics_features(matrix_15x6):
    """
    Extracts coordinate-invariant and kinetic coupling features.
    Note: Since UCI features are uncalibrated integer sensor counts,
    these represent signal magnitudes and dimensionless invariant ratios.
    Input shape: (15, 6) where columns are [Fx, Fy, Fz, Tx, Ty, Tz]
    """
    mat = np.asarray(matrix_15x6, dtype=np.float64)
    Fx, Fy, Fz = mat[:, 0], mat[:, 1], mat[:, 2]
    Tx, Ty, Tz = mat[:, 3], mat[:, 4], mat[:, 5]
    
    # 1. Resultant force magnitude vector across time
    F_res = np.sqrt(Fx**2 + Fy**2 + Fz**2)
    # 2. Resultant torque magnitude vector across time
    T_res = np.sqrt(Tx**2 + Ty**2 + Tz**2)
    
    # 3. Planar lateral force magnitude
    F_lat = np.sqrt(Fx**2 + Fy**2)
    
    # Dynamics and peaks
    f_res_max = float(np.max(F_res))
    f_res_mean = float(np.mean(F_res))
    f_res_std = float(np.std(F_res))
    
    t_res_max = float(np.max(T_res))
    t_res_mean = float(np.mean(T_res))
    t_res_std = float(np.std(T_res))
    
    # Kinetic energy indicators
    f_energy = float(np.sum(F_res**2))
    t_energy = float(np.sum(T_res**2))
    
    # Peak sudden impulse (discrete jerk/shock)
    diff_f = np.abs(np.diff(F_res))
    peak_impact = float(np.max(diff_f)) if len(diff_f) > 0 else 0.0
    
    # Cross-axis moment power coupling: Fx*Ty - Fy*Tx
    # Physical intuition: shear forces producing orthogonal wrist pitch/roll
    coupling_power = float(np.sum(Fx * Ty - Fy * Tx))
    
    # Axial vs lateral dominance
    vert_sum = float(np.sum(Fz**2))
    lat_sum = float(np.sum(F_lat**2))
    vert_dominance = vert_sum / (lat_sum + 1e-6)
    
    # Torsional yaw ratio: Tz^2 / (Tx^2 + Ty^2)
    t_axial_sum = float(np.sum(Tz**2))
    t_lat_sum = float(np.sum(Tx**2 + Ty**2))
    torsion_ratio = t_axial_sum / (t_lat_sum + 1e-6)
    
    feats = {
        'F_resultant_max': f_res_max,
        'F_resultant_mean': f_res_mean,
        'F_resultant_std': f_res_std,
        'T_resultant_max': t_res_max,
        'T_resultant_mean': t_res_mean,
        'T_resultant_std': t_res_std,
        'F_kinetic_energy': f_energy,
        'T_rotational_energy': t_energy,
        'peak_impact_magnitude': peak_impact,
        'cross_channel_moment_coupling': coupling_power,
        'vertical_force_dominance_ratio': vert_dominance,
        'torsional_torque_ratio': torsion_ratio,
        'lateral_force_mean': float(np.mean(F_lat))
    }
    return feats

def extract_physics_dataset(matrices_nx15x6):
    """
    Extracts physics-informed features for batch of observations.
    Returns:
        np.ndarray of shape (N, 13), list of feature names (13)
    """
    n_samples = matrices_nx15x6.shape[0]
    sample_feats = extract_physics_features(matrices_nx15x6[0])
    feat_names = list(sample_feats.keys())
    
    out_matrix = np.zeros((n_samples, len(feat_names)), dtype=np.float64)
    for i in range(n_samples):
        d = extract_physics_features(matrices_nx15x6[i])
        out_matrix[i] = [d[k] for k in feat_names]
    return out_matrix, feat_names
