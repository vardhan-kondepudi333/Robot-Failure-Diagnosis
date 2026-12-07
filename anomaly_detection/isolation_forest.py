import numpy as np
from sklearn.ensemble import IsolationForest

class RobotIsolationForest:
    def __init__(self, contamination=0.1, random_state=42):
        self.contamination = contamination
        self.random_state = random_state
        self.model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=100
        )
        self.is_fitted = False
        
    def fit(self, X_nominal):
        """Fit strictly on nominal/normal training instances."""
        self.model.fit(X_nominal)
        self.is_fitted = True
        return self
        
    def predict(self, X):
        """
        Returns:
            binary array where 1 = Anomaly / Failure, 0 = Nominal
        """
        raw_preds = self.model.predict(X) # 1 for inlier, -1 for outlier
        return np.where(raw_preds == -1, 1, 0)
        
    def score_samples(self, X):
        """
        Returns continuous anomaly score: higher = more anomalous.
        """
        # score_samples returns negative anomaly score (lower is more anomalous)
        # We invert so higher = more anomalous
        return -self.model.score_samples(X)
