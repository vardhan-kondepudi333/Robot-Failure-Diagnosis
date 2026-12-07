import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

class FeatureNormalizer:
    def __init__(self, method='standard'):
        """
        method: 'standard', 'minmax', or 'robust'
        """
        self.method = method.lower()
        if self.method == 'standard':
            self.scaler = StandardScaler()
        elif self.method == 'minmax':
            self.scaler = MinMaxScaler()
        elif self.method == 'robust':
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown scaling method: {method}")
        self.is_fitted = False
        
    def fit(self, X_train):
        """Fit scaler strictly on training data."""
        self.scaler.fit(X_train)
        self.is_fitted = True
        return self
        
    def transform(self, X):
        """Transform data using fitted parameters."""
        if not self.is_fitted:
            raise RuntimeError("Scaler must be fitted before transforming.")
        return self.scaler.transform(X)
        
    def fit_transform(self, X_train):
        """Fit on train and transform train."""
        self.fit(X_train)
        return self.transform(X_train)
        
    def inverse_transform(self, X_scaled):
        if not self.is_fitted:
            raise RuntimeError("Scaler must be fitted before inverse transform.")
        return self.scaler.inverse_transform(X_scaled)
