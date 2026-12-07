import pandas as pd
from sklearn.inspection import permutation_importance

def compute_permutation_importance(model, X_val, y_val, feature_names, n_repeats=10, random_state=42):
    """
    Computes model-agnostic permutation importance on validation data.
    """
    res = permutation_importance(
        model, X_val, y_val,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1
    )
    df = pd.DataFrame({
        'feature_name': feature_names,
        'importance_mean': res.importances_mean,
        'importance_std': res.importances_std
    }).sort_values(by='importance_mean', ascending=False).reset_index(drop=True)
    return df
