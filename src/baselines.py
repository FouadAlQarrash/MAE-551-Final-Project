from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from . import config
except ImportError:
    import config


class RidgeRegression:
    name = "Ridge Regression"

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    @property
    def coef(self):
        return self.model.named_steps["ridge"].coef_


class RandomForest:
    name = "Random Forest"

    def __init__(self, n_estimators: int = 500, random_state: int = config.SEED):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_features=1.0,
            min_samples_leaf=1,
            random_state=random_state,
            n_jobs=-1,
        )

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)

    @property
    def feature_importances_(self):
        return self.model.feature_importances_


def make_baselines():
    return {
        "Ridge Regression": RidgeRegression(alpha=1.0),
        "Random Forest": RandomForest(),
    }
