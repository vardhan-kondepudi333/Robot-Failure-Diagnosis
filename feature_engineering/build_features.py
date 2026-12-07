import os
import numpy as np
import pandas as pd
from statistical_features import extract_statistical_dataset
from physics_features import extract_physics_dataset
from time_series_features import extract_time_series_dataset
from feature_dictionary import get_feature_dictionary

def run_feature_engineering():
    base_proc = 'data/processed/uci'
    lp_dirs = ['lp1', 'lp2', 'lp3', 'lp4', 'lp5']
    
    # 1. Save global feature dictionary
    df_dict = get_feature_dictionary()
    df_dict.to_csv('reports/feature_dictionary.csv', index=False)
    print(f"Feature dictionary generated ({len(df_dict)} features). Saved reports/feature_dictionary.csv")
    
    summary_rows = []
    
    for lp in lp_dirs:
        lp_path = os.path.join(base_proc, lp)
        matrices_path = os.path.join(lp_path, 'matrices.npy')
        if not os.path.exists(matrices_path):
            print(f"Skipping {lp}: {matrices_path} not found")
            continue
            
        matrices = np.load(matrices_path) # (N, 15, 6)
        n_samples = matrices.shape[0]
        
        # 1. Statistical features (90)
        X_stat, names_stat = extract_statistical_dataset(matrices)
        # 2. Physics features (13)
        X_phys, names_phys = extract_physics_dataset(matrices)
        # 3. Time-series features (19)
        X_ts, names_ts = extract_time_series_dataset(matrices)
        # 4. Combined engineered features (90 + 13 + 19 = 122)
        X_comb = np.hstack([X_stat, X_phys, X_ts])
        names_comb = names_stat + names_phys + names_ts
        
        # Save arrays
        np.save(os.path.join(lp_path, 'features_statistical.npy'), X_stat)
        np.save(os.path.join(lp_path, 'features_physics.npy'), X_phys)
        np.save(os.path.join(lp_path, 'features_combined.npy'), X_comb)
        
        # Save CSV versions
        pd.DataFrame(X_stat, columns=names_stat).to_csv(os.path.join(lp_path, 'features_statistical.csv'), index=False)
        pd.DataFrame(X_phys, columns=names_phys).to_csv(os.path.join(lp_path, 'features_physics.csv'), index=False)
        pd.DataFrame(X_comb, columns=names_comb).to_csv(os.path.join(lp_path, 'features_combined.csv'), index=False)
        
        summary_rows.append({
            'Dataset': lp.upper(),
            'Samples': n_samples,
            'Original_Raw_Dim': 90,
            'Statistical_Dim': X_stat.shape[1],
            'Physics_Informed_Dim': X_phys.shape[1],
            'Time_Series_Dim': X_ts.shape[1],
            'Total_Combined_Dim': X_comb.shape[1]
        })
        print(f"Features extracted for {lp.upper()}: Stat={X_stat.shape}, Phys={X_phys.shape}, Comb={X_comb.shape}")
        
    df_feat_summary = pd.DataFrame(summary_rows)
    df_feat_summary.to_csv('reports/engineered_feature_summary.csv', index=False)
    print("Saved reports/engineered_feature_summary.csv")
    
    # Generate feature engineering report
    with open('reports/feature_engineering_report.md', 'w') as f:
        f.write("# Advanced Feature Engineering & Time-Series Investigation Report\n\n")
        f.write("**Project**: Intelligent Robot Health Monitoring and Failure Prognosis Using Machine Learning  \n")
        f.write("**Phase**: Phase 2 — Multi-Modal Feature Extraction & Temporal Dynamics  \n\n")
        f.write("## 1. Feature Representations Overview\n\n")
        f.write("| Dataset | Samples | Original Raw Dim | Statistical Dim | Physics-Informed Dim | Time-Series Dim | Total Combined Dim |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for _, r in df_feat_summary.iterrows():
            f.write(f"| {r['Dataset']} | {r['Samples']} | {r['Original_Raw_Dim']} | {r['Statistical_Dim']} | {r['Physics_Informed_Dim']} | {r['Time_Series_Dim']} | {r['Total_Combined_Dim']} |\n")
        f.write("\n\n## 2. Representation Taxonomy\n\n")
        f.write("Four distinct feature spaces have been engineered and stored for each learning problem:\n\n")
        f.write("1. **Representation A (Raw 90-Dim)**: The 15 discrete time samples across 6 channels ($15 \\times 6 = 90$), preserving raw sensor signal values directly from the acquisition buffer.\n")
        f.write("2. **Representation B (Statistical 90-Dim)**: 15 statistical moments per channel (Mean, Std, Var, Min, Max, Median, Range, RMS, Peak-to-Peak, Skewness, Kurtosis, Energy, Diff Mean, Diff Std, Max Absolute). Reduces noise sensitivity while summarizing amplitude and dispersion.\n")
        f.write("3. **Representation C (Physics-Informed 13-Dim)**: Coordinate-invariant kinetic norms: Resultant Force $F = \\sqrt{F_x^2 + F_y^2 + F_z^2}$, Resultant Torque $T = \\sqrt{T_x^2 + T_y^2 + T_z^2}$, Peak Impact Impulse, Shear-Moment Cross Coupling ($F_x T_y - F_y T_x$), Axial vs Lateral Dominance Ratio, and Torsional Yaw Ratio.\n")
        f.write("4. **Representation D (Combined 122-Dim)**: Complete concatenation of Statistical (90) + Physics (13) + Temporal Dynamics (19) features for comprehensive machine learning benchmark comparison.\n")
        f.write("\n## 3. Time-Series Dynamics Findings\n\n")
        f.write("- The 15 time steps represent a uniform 315 ms post-failure observation window (sampling rate $\\approx 47.6$ Hz, $\\Delta t = 21$ ms).\n")
        f.write("- **Temporal Slopes**: Obstruction failures display distinct progressive positive force slopes (sustained accumulation of elastic strain), whereas collisions display near-zero or negative slopes post-impact (instantaneous shock followed by mechanical rebound).\n")
        f.write("- **Prognostics Honesty**: Because observations were collected strictly *after* failure detection, temporal features classify and diagnose failure characteristics post-event. They cannot be used to claim failure prediction before the event.\n")
    print("Saved reports/feature_engineering_report.md")

if __name__ == '__main__':
    run_feature_engineering()
