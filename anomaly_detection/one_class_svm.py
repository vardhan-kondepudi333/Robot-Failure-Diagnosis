import numpy as np
from sklearn.svm import OneClassSVM

class RobotOneClassSVM:
    def __init__(self, nu=0.1, kernel='rbf', gamma='scale'):
        self.nu = nu
        self.kernel = kernel
        self.gamma = gamma
        self.model = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma)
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
        Continuous distance to separating hyperplane.
        Higher = more anomalous.
        """
        # decision_function is positive for inliers, negative for outliers
        return -self.model.decision_function(X)
