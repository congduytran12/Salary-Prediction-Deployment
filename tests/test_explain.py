"""The explanation must add up exactly to the estimate. Uses the committed model."""
import os

import numpy as np
import pytest

import predict_page
import salary_explain
from salary_data import EDUCATION_LEVELS

pytestmark = pytest.mark.skipif(
    not os.path.exists(predict_page.MODEL_PATH), reason="saved_steps.pkl.gz not present"
)


@pytest.fixture(scope="module")
def data():
    return predict_page.load_model.__wrapped__(predict_page.MODEL_PATH)


CASES = [
    ("United States of America", "Master’s degree", 8, "Back-end", ["Python", "Go"]),
    ("India", "Bachelor’s degree", 0, "Full-stack", []),
    ("Germany", "Post grad", 25, "Data & ML", ["Python", "Java", "C++"]),
]


@pytest.mark.parametrize("country,education,years,role,languages", CASES)
def test_base_plus_changes_equals_the_estimate(data, country, education, years, role, languages):
    if country not in data["countries"]:
        pytest.skip("country not in the model")
    X = predict_page.make_row(country, education, years, data["year"], role, languages)
    base, rows = salary_explain.explain(data["model"], X)
    estimate = float(data["model"].predict(X)[0])
    assert base + sum(change for _, change in rows) == pytest.approx(estimate, abs=8.0)  # rows under $0.5 are dropped (13 answers)
    assert [abs(c) for _, c in rows] == sorted((abs(c) for _, c in rows), reverse=True)


def test_labels_name_the_answer(data):
    country = data["countries"][0]
    X = predict_page.make_row(country, EDUCATION_LEVELS[1], 4, data["year"], "Back-end", ["Python"])
    _, rows = salary_explain.explain(data["model"], X)
    names = [n for n, _ in rows]
    assert all("(" in n or ": " in n for n in names), names
    assert "Years of experience (4)" in names or "Country (%s)" % country in names


def test_source_column_and_label():
    assert salary_explain.source_column("cat__Country_United States of America") == "Country"
    assert salary_explain.source_column("cat__EdLevel_Master’s degree") == "EdLevel"
    assert salary_explain.source_column("remainder__Lang_Python") == "Lang_Python"
    assert salary_explain.label("Lang_Python", 1) == "Python: used"
    assert salary_explain.label("Lang_Go", 0) == "Go: not used"
    assert salary_explain.label("YearsCodePro", 3.0) == "Years of experience (3)"


def test_experience_curve_has_31_points(data):
    curve = predict_page.experience_curve(data["model"], data["countries"][0], EDUCATION_LEVELS[0], data["year"])
    assert list(curve.index) == list(range(31)) and np.isfinite(curve.values).all()


def test_page_shows_the_explanation():
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=60).run()
    assert not at.expander  # nothing before the button is pressed
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert [e.label for e in at.expander] == ["Why this estimate?"]


def test_tree_explanation_is_exact_and_boosted_explanation_adds_up():
    import salary_model
    import train_model
    from test_salary import synthetic_survey
    df = synthetic_survey()
    X, y = df[train_model.FEATURES], df["Salary"]
    tree = salary_model.IntervalTree(train_model.make_pipeline(
        train_model.DecisionTreeRegressor(min_samples_leaf=20, random_state=0)).fit(X, y)).fit_intervals(X, y)
    boost = salary_model.BoostedModel(salary_model.boosting_pipeline(max_iter=60).fit(X, y)).fit_intervals(X, y)
    row = X.iloc[[5]]
    for model, tolerance in ((tree, 1.0), (boost, 8.0)):
        base, rows = salary_explain.explain(model, row)
        assert base + sum(change for _, change in rows) == pytest.approx(float(model.predict(row)[0]), abs=tolerance)
    base1, rows1 = salary_explain.explain(boost, row)
    base2, rows2 = salary_explain.explain(boost, row)
    assert (base1, rows1) == (base2, rows2)  # same answer every time


def test_boosted_explanation_credits_an_answer_the_model_really_uses():
    import salary_model
    import train_model
    from test_salary import synthetic_survey
    df = synthetic_survey()
    X, y = df[train_model.FEATURES], df["Salary"]
    boost = salary_model.BoostedModel(salary_model.boosting_pipeline(max_iter=60).fit(X, y)).fit_intervals(X, y)
    rich = X[X["Country"] == "United States of America"].iloc[[0]]
    _, rows = salary_explain.explain(boost, rich)
    assert rows and rows[0][0].startswith("Country") and rows[0][1] > 0
