"""Explain one salary estimate.

The deployed model is a decision tree, so an estimate can be taken apart exactly: walking from the root to the
leaf, every split moves the expected salary from the mean of the rows on one side to the mean of the rows on the
other side, and that change belongs to the feature the split tests. Added up, the changes give the estimate:

    estimate = average salary of all training rows + sum of the changes of every feature

No extra library and no approximation. Features that no split on the path tests change nothing.
Kept apart from the Streamlit page so it can be tested without it.
"""
import numpy as np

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
