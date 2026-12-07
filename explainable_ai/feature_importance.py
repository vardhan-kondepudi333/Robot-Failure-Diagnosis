import numpy as np
import pandas as pd

def compute_gini_importance(tree_model, feature_names):
    """
    Extracts MDI (Mean Decrease in Impurity / Gini Importance).
    """
    if not hasattr(tree_model, 'feature_importances_'):
        raise AttributeError("Model does not have feature_importances_ attribute.")
        
    importances = tree_model.feature_importances_
    df = pd.DataFrame({
        'feature_name': feature_names,
        'importance': importances
    }).sort_values(by='importance', ascending=False).reset_index(drop=True)
    return df
