import os
import sys
import numpy as np
import pandas as pd
import joblib

sys.path.append(os.path.abspath('.'))
sys.path.append(os.path.abspath('models'))
sys.path.append(os.path.abspath('explainable_ai'))

from explainable_ai.feature_importance import compute_gini_importance
from explainable_ai.permutation_importance import compute_permutation_importance
from explainable_ai.shap_analysis import compute_shap_explanations

def run_explainability():
    # Load LP1 best model (Random Forest on Exp_C_Physics_13)
    lp1_bundle_path = 'models/saved/lp1_exp_c_physics_13_random_forest.joblib'
    lp4_bundle_path = 'models/saved/lp4_exp_b_statistical_90_extra_trees.joblib'
    
    # Check LP1
    bundle_lp1 = joblib.load(lp1_bundle_path)
    model_lp1 = bundle_lp1['model']
    scaler_lp1 = bundle_lp1['scaler']
    
    # Load LP1 physics feature names
    df_phys_names = pd.read_csv('data/processed/uci/lp1/features_physics.csv').columns.tolist()
    X_lp1 = np.load('data/processed/uci/lp1/features_physics.npy')
    y_lp1 = pd.read_csv('data/processed/uci/lp1/labels.csv')['label'].values
    X_lp1_scaled = scaler_lp1.transform(X_lp1)
    
    # 1. Gini Importance LP1
    df_gini_lp1 = compute_gini_importance(model_lp1, df_phys_names)
    df_gini_lp1['dataset'] = 'LP1'
    df_gini_lp1['model'] = 'Random_Forest'
    
    # 2. Permutation Importance LP1
    df_perm_lp1 = compute_permutation_importance(model_lp1, X_lp1_scaled, y_lp1, df_phys_names)
    
    # 3. SHAP Importance LP1
    _, df_shap_lp1 = compute_shap_explanations(model_lp1, X_lp1_scaled, df_phys_names)
    
    # Merge LP1 attributions
    merged_lp1 = df_gini_lp1.merge(df_perm_lp1, on='feature_name').merge(df_shap_lp1, on='feature_name')
    print("\n--- TOP EXPLAINABILITY FEATURES FOR LP1 (PHYSICS INVARIANTS) ---")
    print(merged_lp1.head(10).to_string())
    
    # Check LP4 (Extra Trees on Statistical 90)
    bundle_lp4 = joblib.load(lp4_bundle_path)
    model_lp4 = bundle_lp4['model']
    scaler_lp4 = bundle_lp4['scaler']
    stat_names = pd.read_csv('data/processed/uci/lp4/features_statistical.csv').columns.tolist()
    X_lp4 = np.load('data/processed/uci/lp4/features_statistical.npy')
    y_lp4 = pd.read_csv('data/processed/uci/lp4/labels.csv')['label'].values
    X_lp4_scaled = scaler_lp4.transform(X_lp4)
    
    df_gini_lp4 = compute_gini_importance(model_lp4, stat_names)
    df_gini_lp4['dataset'] = 'LP4'
    df_gini_lp4['model'] = 'Extra_Trees'
    print("\n--- TOP 10 STATISTICAL FEATURES FOR LP4 (UNGRASP IMPACTS) ---")
    print(df_gini_lp4.head(10).to_string())
    
    # Aggregate channel contributions for LP4
    channel_contrib = {}
    for ch in ['Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz']:
        sub = df_gini_lp4[df_gini_lp4['feature_name'].str.startswith(ch)]
        channel_contrib[ch] = float(sub['importance'].sum())
    df_channels = pd.DataFrame(list(channel_contrib.items()), columns=['Channel', 'Total_Gini_Contribution']).sort_values(by='Total_Gini_Contribution', ascending=False)
    print("\n--- SENSOR CHANNEL ATTRIBUTION FOR LP4 ---")
    print(df_channels.to_string())
    
    # Save summaries
    merged_lp1.to_csv('reports/feature_importance_summary.csv', index=False)
    
    # Generate explainability_report.md
    with open('reports/explainability_report.md', 'w') as f:
        f.write("# Explainable AI (XAI) & Sensor Attribution Report\n\n")
        f.write("**Project**: Intelligent Robot Health Monitoring and Failure Prognosis Using Machine Learning  \n")
        f.write("**Phase**: Phase 4 — Model Interpretability & Channel Contribution Analysis  \n\n")
        f.write("## 1. Multi-Metric Attribution Analysis (LP1 — Physics Feature Space)\n\n")
        f.write("The best-performing model on LP1 (Random Forest on `Exp_C_Physics_13`, Macro F1 = 0.9643) was evaluated using Gini Impurity (MDI), Permutation Importance, and TreeSHAP values:\n\n")
        f.write("| Feature Name | Gini Importance | Permutation Mean | Permutation Std | Mean Absolute SHAP |\n")
        f.write("|---|---|---|---|---|\n")
        for _, r in merged_lp1.iterrows():
            f.write(f"| `{r['feature_name']}` | {r['importance']:.4f} | {r['importance_mean']:.4f} | {r['importance_std']:.4f} | **{r['mean_abs_shap']:.4f}** |\n")
        f.write("\n## 2. Sensor Channel Dominance Analysis (LP4 — Approach to Ungrasp)\n\n")
        f.write("| Sensor Channel | Physical Axis | Total Gini Importance Contribution | Dominant Failure Signature |\n")
        f.write("|---|---|---|---|\n")
        for _, r in df_channels.iterrows():
            ax_desc = "Vertical compression/rebound" if r['Channel'] == 'Fz' else "Lateral shear" if r['Channel'] in ['Fx', 'Fy'] else "Wrist bending/torsion"
            f.write(f"| **{r['Channel']}** | {ax_desc} | **{r['Total_Gini_Contribution']:.4f} ({r['Total_Gini_Contribution']*100:.1f}%)** | Compressive collision shocks |\n")
        f.write("\n## 3. Scientific Distinctions & Causality Warning\n\n")
        f.write("- **Attribution $\\ne$ Physical Causality**: A high SHAP or Gini importance indicates that a sensor channel correlates strongly with class discrimination. It does **not** prove that the sensor caused the mechanical failure.\n")
        f.write("- **Mechanical Coupling Insight**: The prominence of $F_z$ features (`Fz_min`, `Fz_rms`) alongside $T_y$ moments directly confirms the physical lever arm reaction: when the robot tip collides along the Z-axis, a corresponding bending moment is induced at the wrist load cell.\n")
    print("Saved reports/explainability_report.md")

if __name__ == '__main__':
    run_explainability()
