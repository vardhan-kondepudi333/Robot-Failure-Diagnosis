import pandas as pd

CHANNEL_NAMES = ['Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz']

def get_feature_dictionary():
    dict_rows = []
    
    # 1. Statistical Features (90 features: 15 per channel * 6 channels)
    stat_types = [
        ('mean', 'Arithmetic mean of 15 samples', 'mu = sum(x) / 15', 'Central sensor tendency', 'Sensor counts'),
        ('std', 'Standard deviation', 'sigma = sqrt(sum(x - mu)^2 / 15)', 'Signal dispersion / noise level', 'Sensor counts'),
        ('var', 'Signal variance', 'sigma^2', 'Second central moment / dynamic spread', 'Counts^2'),
        ('min', 'Minimum recorded value', 'min(x)', 'Peak negative shock excursion', 'Sensor counts'),
        ('max', 'Maximum recorded value', 'max(x)', 'Peak positive impact excursion', 'Sensor counts'),
        ('median', 'Median value', 'median(x)', 'Robust central tendency', 'Sensor counts'),
        ('range', 'Peak-to-peak range', 'max(x) - min(x)', 'Total dynamic excursion breadth', 'Sensor counts'),
        ('rms', 'Root mean square', 'sqrt(mean(x^2))', 'Quadratic signal power', 'Sensor counts'),
        ('p2p', 'Peak-to-peak amplitude', 'max(x) - min(x)', 'Transient swing magnitude', 'Sensor counts'),
        ('skew', 'Sample skewness', 'E[(x - mu)^3] / sigma^3', 'Asymmetry of force distribution', 'Dimensionless'),
        ('kurt', 'Sample excess kurtosis', 'E[(x - mu)^4] / sigma^4 - 3', 'Tailedness / impulsive outlier presence', 'Dimensionless'),
        ('energy', 'Total discrete signal energy', 'sum(x^2)', 'Cumulative work / energy proxy', 'Counts^2'),
        ('diff_mean', 'Mean of first differences', 'mean(x[t] - x[t-1])', 'Average directional rate of change', 'Counts/sample'),
        ('diff_std', 'Std of first differences', 'std(x[t] - x[t-1])', 'Jerkiness / high-frequency vibration', 'Counts/sample'),
        ('max_abs', 'Maximum absolute magnitude', 'max(|x|)', 'Maximum shock magnitude regardless of sign', 'Sensor counts')
    ]
    
    for ch in CHANNEL_NAMES:
        for st_name, desc, formula, meaning, unit in stat_types:
            dict_rows.append({
                'feature_name': f"{ch}_{st_name}",
                'group': 'Statistical',
                'channel': ch,
                'formula': formula,
                'physical_meaning': f"{ch} {meaning}",
                'calculation_method': desc,
                'units': unit,
                'reason_for_inclusion': 'Captures non-linear amplitude, dispersion, and impulse dynamics per channel'
            })
            
    # 2. Physics-Informed Invariant Features
    phys_types = [
        ('F_resultant_max', 'max_t sqrt(Fx^2 + Fy^2 + Fz^2)', 'Peak 3D resultant force magnitude', 'Dimension-invariant mechanical shock peak'),
        ('F_resultant_mean', 'mean_t sqrt(Fx^2 + Fy^2 + Fz^2)', 'Average 3D resultant force magnitude', 'Baseline kinetic loading throughout observation'),
        ('F_resultant_std', 'std_t sqrt(Fx^2 + Fy^2 + Fz^2)', 'Variation in resultant force', 'Fluctuation and instability of contact'),
        ('T_resultant_max', 'max_t sqrt(Tx^2 + Ty^2 + Tz^2)', 'Peak 3D resultant torque magnitude', 'Peak rotational moment shock'),
        ('T_resultant_mean', 'mean_t sqrt(Tx^2 + Ty^2 + Tz^2)', 'Average 3D resultant torque', 'Baseline rotational resistance'),
        ('T_resultant_std', 'std_t sqrt(Tx^2 + Ty^2 + Tz^2)', 'Variation in resultant torque', 'Rotational vibration and binding instability'),
        ('F_kinetic_energy', 'sum_t (Fx^2 + Fy^2 + Fz^2)', 'Total resultant force energy proxy', 'Cumulative kinetic impact severity'),
        ('T_rotational_energy', 'sum_t (Tx^2 + Ty^2 + Tz^2)', 'Total resultant torque energy proxy', 'Cumulative torsional stress energy'),
        ('peak_impact_magnitude', 'max_t |F_res[t] - F_res[t-1]|', 'Maximum single-step force change', 'Discrete contact impulse / collision jerk'),
        ('cross_channel_moment_coupling', 'sum_t (Fx*Ty - Fy*Tx)', 'Shear-moment cross product', 'Mechanical levering cross-talk between shear forces and pitch moments'),
        ('vertical_force_dominance_ratio', 'sum(Fz^2) / sum(Fx^2 + Fy^2 + eps)', 'Axial to lateral force ratio', 'Indicates whether collision was strictly axial or lateral shear'),
        ('torsional_torque_ratio', 'sum(Tz^2) / sum(Tx^2 + Ty^2 + eps)', 'Torsional yaw to bending ratio', 'Indicates pure twisting vs wrist bending moments'),
        ('lateral_force_mean', 'mean_t sqrt(Fx^2 + Fy^2)', 'Average lateral shear force', 'Measures lateral misalignment resistance')
    ]
    for p_name, formula, desc, reason in phys_types:
        dict_rows.append({
            'feature_name': p_name,
            'group': 'Physics-Informed',
            'channel': 'Spatial Invariant (Fx,Fy,Fz,Tx,Ty,Tz)',
            'formula': formula,
            'physical_meaning': desc,
            'calculation_method': desc,
            'units': 'Sensor counts (invariant norm)',
            'reason_for_inclusion': reason
        })
        
    # 3. Time-Series Dynamic Features
    for ch in CHANNEL_NAMES:
        dict_rows.append({
            'feature_name': f"{ch}_temporal_slope",
            'group': 'Time-Series',
            'channel': ch,
            'formula': 'polyfit(t, ch, 1)[0]',
            'physical_meaning': f"Linear force/torque drift rate along {ch}",
            'calculation_method': 'First-order polynomial fit over 15 sample steps',
            'units': 'Counts/sample',
            'reason_for_inclusion': 'Detects sustained force build-up (obstruction) vs instantaneous pulse (collision)'
        })
        dict_rows.append({
            'feature_name': f"{ch}_early_late_delta",
            'group': 'Time-Series',
            'channel': ch,
            'formula': 'mean(ch[10:]) - mean(ch[:5])',
            'physical_meaning': f"Post-impact relaxation or force escalation in {ch}",
            'calculation_method': 'Difference between final 5 steps and initial 5 steps',
            'units': 'Sensor counts',
            'reason_for_inclusion': 'Separates elastic bounce from locked binding'
        })
        dict_rows.append({
            'feature_name': f"{ch}_zero_crossings",
            'group': 'Time-Series',
            'channel': ch,
            'formula': 'sum(sign_change)',
            'physical_meaning': f"Oscillation count across zero baseline for {ch}",
            'calculation_method': 'Count of discrete sign inversions',
            'units': 'Count',
            'reason_for_inclusion': 'Quantifies high-frequency mechanical ringing'
        })
    dict_rows.append({
        'feature_name': 'F_resultant_temporal_slope',
        'group': 'Time-Series',
        'channel': 'F_res',
        'formula': 'polyfit(t, F_res, 1)[0]',
        'physical_meaning': 'Rate of total contact force escalation or decay',
        'calculation_method': 'Linear slope of resultant force vector',
        'units': 'Counts/sample',
        'reason_for_inclusion': 'Identifies whether total contact force is intensifying'
    })
    
    return pd.DataFrame(dict_rows)
