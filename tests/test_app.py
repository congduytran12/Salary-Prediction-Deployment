"""Smoke tests for the committed model and the Streamlit pages."""
import os
from pathlib import Path

import pytest

import predict_page
from salary_data import EDUCATION_LEVELS, MAX_SALARY, MIN_SALARY

pytestmark = pytest.mark.skipif(
    not os.path.exists(predict_page.MODEL_PATH), reason="saved_steps.pkl.gz not present"
)


def test_saved_model_loads_and_predicts():
    data = predict_page.load_model.__wrapped__(predict_page.MODEL_PATH)
    assert data["countries"]
    salary = predict_page.predict_salary(
        data["model"], data["countries"][0], EDUCATION_LEVELS[0], 5, data["year"]
    )
    assert 5_000 < salary < 400_000
    est, low, high = predict_page.predict_range(
        data["model"], data["countries"][0], EDUCATION_LEVELS[0], 5, data["year"], "Back-end", ["Python", "Go"]
    )
    assert MIN_SALARY <= est <= MAX_SALARY and MIN_SALARY <= low <= high <= MAX_SALARY


def test_the_committed_model_keeps_the_promises_the_page_makes():
    model = predict_page.load_model.__wrapped__(predict_page.MODEL_PATH)["model"]
    assert model.calibrated and model.monotone_in_experience  # the 80% range and the experience constraint


def test_more_experience_not_cheaper_on_average():
    data = predict_page.load_model.__wrapped__(predict_page.MODEL_PATH)
    c, e = data["countries"][0], EDUCATION_LEVELS[0]
    junior = predict_page.predict_salary(data["model"], c, e, 0, data["year"])
    senior = predict_page.predict_salary(data["model"], c, e, 20, data["year"])
    assert senior > junior


def test_app_runs_both_pages():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=60).run()
    assert not at.exception
    at.radio[0].set_value("Explore")
    at.run()
    assert not at.exception


def test_predict_page_shows_metric_and_range():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=60).run()
    assert at.selectbox[0].value == "United States of America"  # a common default, not the first in the alphabet
    at.button[0].click().run()
    assert not at.exception
    assert at.metric[0].label == "Estimated salary per year"
    assert at.metric[0].value.startswith("$")
    texts = [m.value for m in at.markdown]
    assert any("Salary range: **$" in t and "built to contain the real salary of about 80%" in t for t in texts)
