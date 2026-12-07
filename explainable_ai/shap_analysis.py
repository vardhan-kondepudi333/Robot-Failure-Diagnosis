import shap
import numpy as np
import pandas as pd

def compute_shap_explanations(tree_model, X_scaled, feature_names):
    """
    Computes TreeSHAP values for tree ensemble models.
    Returns:
        shap_values, explanation dataframe
    """
    explainer = shap.TreeExplainer(tree_model)
    shap_values = explainer.shap_values(X_scaled)
    
    # Handle multi-class vs binary output shapes
    # In newer shap versions, shap_values can be (N, n_features, n_classes) or list of arrays
    if isinstance(shap_values, list):
        # Average absolute SHAP across classes and instances
        mean_abs_shap = np.mean([np.mean(np.abs(sv), axis=0) for sv in shap_values], axis=0)
    elif shap_values.ndim == 3:
        mean_abs_shap = np.mean(np.mean(np.abs(shap_values), axis=2), axis=0)
    else:
        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
        
    df_shap = pd.DataFrame({
        'feature_name': feature_names,
        'mean_abs_shap': mean_abs_shap
    }).sort_values(by='mean_abs_shap', ascending=False).reset_index(drop=True)
    
    return shap_values, df_shap
