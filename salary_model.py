"""A decision tree that also returns a salary range.

The range comes from the training salaries that ended up in the same leaf as the prediction:
the 10th and 90th percentile of those salaries is an 80% interval for developers like the one asked about.
Kept in its own module so the pickled model can be loaded by the app (`import salary_model`).
"""
import numpy as np
from sklearn.pipeline import Pipeline

QUANTILES = (0.1, 0.9)


class IntervalTree:
    """Wraps a fitted Pipeline(prep, DecisionTreeRegressor) and stores per-leaf salary percentiles."""

    def __init__(self, pipeline: Pipeline, quantiles=QUANTILES):
        self.pipeline = pipeline
        self.quantiles = quantiles
        self.leaf_low = self.leaf_high = None

    @property
    def tree(self):
        return self.pipeline.named_steps["model"]

    def _leaves(self, X):
        return self.tree.apply(self.pipeline.named_steps["prep"].transform(X))

    def fit_intervals(self, X, y):
        """Record the percentiles of y in every leaf (X, y: the data the tree was fitted on)."""
        leaves = self._leaves(X)
        y = np.asarray(y, dtype=float)
        order = np.argsort(leaves, kind="stable")
        leaves, y = leaves[order], y[order]
        ids, starts = np.unique(leaves, return_index=True)
        n = self.tree.tree_.node_count
        self.leaf_low, self.leaf_high = np.full(n, np.nan), np.full(n, np.nan)
        for leaf, group in zip(ids, np.split(y, starts[1:])):
            self.leaf_low[leaf], self.leaf_high[leaf] = np.quantile(group, self.quantiles)
        return self

    def predict(self, X):
        return self.pipeline.predict(X)

    def predict_interval(self, X):
        """(low, high) arrays: percentiles of the salaries of the training rows in the same leaf."""
        leaves = self._leaves(X)
        return self.leaf_low[leaves], self.leaf_high[leaves]
