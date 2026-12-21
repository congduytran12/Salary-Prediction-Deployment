"""Explain one salary estimate.

The deployed model is a decision tree, so an estimate can be taken apart exactly: walking from the root to the
leaf, every split moves the expected salary from the mean of the rows on one side to the mean of the rows on the
other side, and that change belongs to the feature the split tests. Added up, the changes give the estimate:

    estimate = average salary of all training rows + sum of the changes of every feature

No extra library and no approximation. Features that no split on the path tests change nothing.
Kept apart from the Streamlit page so it can be tested without it.

The gradient boosting model has no such path, so its estimate is taken apart with Shapley values, sampled: an answer
is moved from a typical survey answer to the asked one in random orders, and what each step changes is credited to
that answer. Every order adds up exactly, so base + changes still equals the estimate; only the split between the
answers is an average over orders (explain_boosted).
"""
import numpy as np
import pandas as pd

from salary_data import LANG_COLUMNS, LANGUAGES

LABELS = {"Country": "Country", "EdLevel": "Education", "Role": "Job type",
          "YearsCodePro": "Years of experience", "Year": "Survey year"}
LANGUAGE_OF = dict(zip(LANG_COLUMNS, LANGUAGES))


def source_column(feature_name):
    """The column of the input that an encoded feature comes from (cat__Country_Peru -> Country)."""
    if feature_name.startswith("cat__"):
        return feature_name[len("cat__"):].split("_", 1)[0]
    return feature_name[len("remainder__"):]


def label(column, value):
    if column in LANGUAGE_OF:
        return "%s: %s" % (LANGUAGE_OF[column], "used" if value else "not used")
    value = "%g" % value if isinstance(value, (int, float, np.number)) else value
    return "%s (%s)" % (LABELS.get(column, column), value)


def explain(model, X):
    """Dispatch on the model: the decision tree is taken apart exactly, the boosted model with sampled Shapley values."""
    if hasattr(model, "background"):
        return explain_boosted(model, X)
    return explain_tree(model, X)


def explain_boosted(model, X, orders=24, seed=0):
    """(base, rows) for a BoostedModel. base: the mean estimate over the model's background rows. Each of `orders`
    random orders (and its reverse) moves every answer from the background row to the asked one in turn."""
    columns = list(model.background.columns)
    n = len(columns)
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(n) for _ in range(orders)]
    perms += [p[::-1] for p in perms]
    ranks = np.array([np.argsort(p) for p in perms])                       # position of every column in each order
    step = np.arange(n + 1)[None, :, None]
    moved = ranks[:, None, :] < step                                       # (orders, steps, columns): already the asked value
    background = model.background.to_numpy(dtype=object)
    asked = X[columns].iloc[0].to_numpy(dtype=object)
    values = np.where(moved[:, :, None, :], asked[None, None, None, :], background[None, None, :, :])
    frame = pd.DataFrame(values.reshape(-1, n), columns=columns).astype(model.background.dtypes.to_dict())
    predictions = np.asarray(model.predict(frame)).reshape(len(perms), n + 1, len(background))
    deltas = np.diff(predictions, axis=1).mean(axis=2)                     # (orders, n): the change of each step
    totals = np.zeros(n)
    for perm, delta in zip(perms, deltas):
        totals[perm] += delta
    totals /= len(perms)
    row = X.iloc[0]
    rows = [(label(c, row[c]), float(t)) for c, t in zip(columns, totals) if abs(t) >= 0.5]
    rows.sort(key=lambda r: -abs(r[1]))
    return float(predictions[:, 0, :].mean()), rows


def explain_tree(model, X):
    """(base, rows). base: the mean salary of all training rows. rows: [(label, change in USD)] for the one row in X,
    the biggest change first; base + the sum of the changes equals model.predict(X)."""
    prep = model.pipeline.named_steps["prep"]
    tree = model.tree
    t = tree.tree_
    encoded = prep.transform(X)
    path = tree.decision_path(encoded).indices  # node ids of the path; ids grow from the root to the leaf
    path = sorted(path)
    names = [source_column(n) for n in prep.get_feature_names_out()]
    value = t.value[:, 0, 0]
    changes = {}
    for node, child in zip(path[:-1], path[1:]):
        column = names[t.feature[node]]
        changes[column] = changes.get(column, 0.0) + float(value[child] - value[node])
    row = X.iloc[0]
    rows = [(label(column, row[column]), change) for column, change in changes.items() if abs(change) >= 0.5]
    rows.sort(key=lambda r: -abs(r[1]))
    return float(value[path[0]]), rows
