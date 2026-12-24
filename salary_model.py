"""Salary models that also return a salary range.

IntervalTree (a decision tree): the range is the 10th to 90th percentile of the training salaries that ended up in
the same leaf as the prediction.

BoostedModel (gradient boosting): the range comes from two more boosters trained for the 10th and the 90th percentile,
moved outwards (or inwards) by one number that is measured on rows kept out of their training, so that the range
holds for 80% of such rows (conformalized quantile regression, Romano, Patterson and Candes 2019).

Kept in its own module so the pickled model can be loaded by the app (`import salary_model`).
"""
import numpy as np
from sklearn.pipeline import Pipeline

from salary_data import MAX_SALARY, MIN_SALARY

QUANTILES = (0.1, 0.9)


def settle_crossed(low, high):
    """Where a range's ends have passed each other (a negative offset larger than half its width), put both in the middle."""
    crossed = low > high
    middle = (low + high) / 2
    return np.where(crossed, middle, low), np.where(crossed, middle, high)


class IntervalTree:
    """Wraps a fitted Pipeline(prep, DecisionTreeRegressor) and stores per-leaf salary percentiles.

    It keeps neither promise that the page and the README make for the deployed gradient booster: the range is not
    calibrated (the percentiles come from the rows the tree was fitted on) and the estimate is not constrained to
    rise with experience. The two flags below let the page say so instead of promising them."""

    calibrated = False
    monotone_in_experience = False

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


MONOTONE = {"remainder__YearsCodePro": 1}  # more years of experience never lower the estimate, all else equal
CONFORMAL_ALPHA = 0.2  # 1 - the share of salaries the range is meant to contain (80%)
CALIBRATION_SHARE = 0.2  # share of the rows kept out of the percentile boosters to calibrate their range
MIN_CALIBRATION_ROWS = 20  # with fewer rows than this (tiny test data) the range is left as the boosters give it


def boosting_pipeline(monotone=False, **params):
    """Ordinal-coded Country/EdLevel/Role (used as native categories) followed by a histogram gradient booster.

    monotone=True forces the estimate to be non-decreasing in YearsCodePro (HistGradientBoosting's monotonic_cst,
    given by the name of the encoded column)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.preprocessing import OrdinalEncoder

    prep = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL)],
        remainder="passthrough",
    ).set_output(transform="pandas")  # named columns, so the constraint can name YearsCodePro
    settings = {**BOOST_PARAMS, **params}
    model = HistGradientBoostingRegressor(categorical_features=list(range(len(CATEGORICAL))),
                                          monotonic_cst=MONOTONE if monotone else None, **settings)
    return Pipeline([("prep", prep), ("model", model)])


def conformal_offset(scores, alpha=CONFORMAL_ALPHA):
    """The split-conformal correction for a set of calibration scores: the ceil((n + 1)(1 - alpha))-th smallest.

    A new row that is exchangeable with the n calibration rows has a score at or below it with probability at least
    1 - alpha (Romano, Patterson and Candes 2019, used here for intervals [low - q, high + q])."""
    scores = np.sort(np.asarray(scores, dtype=float))
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        raise ValueError("%d calibration rows are too few for a %.0f%% range" % (n, 100 * (1 - alpha)))
    return float(scores[k - 1])


class BoostedModel:
    """A gradient boosting salary model with the same interface as IntervalTree.

    predict: the boosted trees. predict_interval: two more boosters trained for the 10th and 90th percentile of the
    salary given the answers, moved outwards by q_hat (inwards if it is negative) and cut to the salaries the survey
    data can contain. q_hat is the conformal offset measured on the calibration rows (see fit_intervals).
    background: a fixed sample of survey rows that salary_explain compares with.
    """

    # An older pickle, made before the range was calibrated, has neither: it keeps its raw percentile range.
    q_hat = 0.0
    calibration_rows = 0

    def __init__(self, pipeline: Pipeline, quantiles=QUANTILES):
        self.pipeline = pipeline
        self.quantiles = quantiles
        self.low_model = self.high_model = self.background = None

    @property
    def calibrated(self):
        """True if the range was moved by an offset measured on held-out rows (an older pickle, or a model fitted on
        too few rows to hold any out, was not: its range is the raw output of the two percentile boosters)."""
        return self.calibration_rows > 0

    @property
    def monotone_in_experience(self):
        """True if the estimate is constrained never to fall with more years of experience (see MONOTONE)."""
        return self.pipeline.named_steps["model"].monotonic_cst is not None

    def fit_intervals(self, X, y, calibration_share=CALIBRATION_SHARE, seed=0):
        """Fit the percentile boosters on most rows, calibrate their range on the rest, and pick the background rows.

        X, y: the data the model was fitted on. The calibration rows (a random `calibration_share` of them) are
        not used to fit the percentile boosters; the offset q_hat is the (1 - alpha) quantile of how far the real
        salary lies outside the boosters' range on them. A new row exchangeable with those rows then falls in the
        range with probability at least 1 - alpha = 80%. With very few rows nothing is held out and q_hat stays 0.
        """
        low, high = self.quantiles
        y = np.asarray(y, dtype=float)
        order = np.random.RandomState(seed).permutation(len(X))
        n_cal = int(round(calibration_share * len(X)))
        if n_cal < MIN_CALIBRATION_ROWS or len(X) - n_cal < MIN_CALIBRATION_ROWS:
            fit_rows, cal_rows = order, order[:0]
        else:
            cal_rows, fit_rows = order[:n_cal], order[n_cal:]
        monotone = self.pipeline.named_steps["model"].monotonic_cst is not None
        X_fit, y_fit = X.iloc[fit_rows], y[fit_rows]

        def percentile_booster(q):
            return boosting_pipeline(monotone=monotone, loss="quantile", quantile=q, **QUANTILE_PARAMS).fit(X_fit, y_fit)

        self.low_model, self.high_model = percentile_booster(low), percentile_booster(high)
        self.q_hat, self.calibration_rows = 0.0, len(cal_rows)
        if len(cal_rows):
            lo, hi = self._raw_interval(X.iloc[cal_rows])
            self.q_hat = conformal_offset(np.maximum(lo - y[cal_rows], y[cal_rows] - hi))
        self.background = X.sample(n=min(BACKGROUND_ROWS, len(X)), random_state=0).reset_index(drop=True)
        return self

    def _raw_interval(self, X):
        a, b = self.low_model.predict(X), self.high_model.predict(X)
        return np.minimum(a, b), np.maximum(a, b)

    def predict(self, X):
        return self.pipeline.predict(X)

    def predict_interval(self, X):
        """(low, high) arrays: the 10th and 90th percentile boosters, put in order, moved by q_hat, cut to the data's range."""
        low, high = self._raw_interval(X)
        low, high = settle_crossed(low - self.q_hat, high + self.q_hat)  # crossed only for a negative q_hat
        return np.clip(low, MIN_SALARY, MAX_SALARY), np.clip(high, MIN_SALARY, MAX_SALARY)
