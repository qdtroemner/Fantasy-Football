"""Bagged trees for the projection: the average of BAG HistGradientBoosting models that differ only in seed, each
split considering a random 60% of the inputs. In its own module so saved models refer to `fantasy.bag.Bag`, which
loads the same whether training ran as `python -m fantasy.model` or inside the app."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor

BAG, BAG_MAX_FEATURES = 5, 0.6


class Bag(RegressorMixin, BaseEstimator):
    """Average of BAG HistGradientBoosting models that differ only in seed (with feature subsampling)."""

    def __init__(self, params: dict | None = None):
        self.params = params

    def fit(self, X, y):
        self.members_ = [HistGradientBoostingRegressor(**((self.params or {}) | {"random_state": k,
                                                                         "max_features": BAG_MAX_FEATURES})).fit(X, y)
                         for k in range(BAG)]
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.members_], axis=0)
