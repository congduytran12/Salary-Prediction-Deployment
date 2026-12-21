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


# ---- Gradient boosting -------------------------------------------------------------------------------------------

BOOST_PARAMS = dict(max_iter=600, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=100, l2_regularization=1.0,
                    early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=0)
QUANTILE_PARAMS = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100,
                       early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=0)
CATEGORICAL = ["Country", "EdLevel", "Role"]
BACKGROUND_ROWS = 40  # typical survey answers that the explanation compares one answer against


def boosting_pipeline(**params):
    """Ordinal-coded Country/EdLevel/Role (used as native categories) followed by a histogram gradient booster."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.preprocessing import OrdinalEncoder

    prep = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL)],
        remainder="passthrough",
    )
    settings = {**BOOST_PARAMS, **params}
    model = HistGradientBoostingRegressor(categorical_features=list(range(len(CATEGORICAL))), **settings)
    return Pipeline([("prep", prep), ("model", model)])


class BoostedModel:
    """A gradient boosting salary model with the same interface as IntervalTree.

    predict: the boosted trees. predict_interval: two more boosters trained for the 10th and 90th percentile of
    the salary given the answers. background: a fixed sample of survey rows that salary_explain compares with.
    """

    def __init__(self, pipeline: Pipeline, quantiles=QUANTILES):
        self.pipeline = pipeline
        self.quantiles = quantiles
        self.low_model = self.high_model = self.background = None

    def fit_intervals(self, X, y):
        """Fit the percentile boosters and pick the background rows (X, y: the data the model was fitted on)."""
        low, high = self.quantiles
        self.low_model = boosting_pipeline(loss="quantile", quantile=low, **QUANTILE_PARAMS).fit(X, y)
        self.high_model = boosting_pipeline(loss="quantile", quantile=high, **QUANTILE_PARAMS).fit(X, y)
        self.background = X.sample(n=min(BACKGROUND_ROWS, len(X)), random_state=0).reset_index(drop=True)
        return self

    def predict(self, X):
        return self.pipeline.predict(X)

    def predict_interval(self, X):
        """(low, high) arrays: the 10th and 90th percentile boosters, put in order."""
        a, b = self.low_model.predict(X), self.high_model.predict(X)
        return np.minimum(a, b), np.maximum(a, b)
