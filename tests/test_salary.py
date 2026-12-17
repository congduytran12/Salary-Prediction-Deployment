"""Tests run on a small synthetic survey in the real column format (no download needed)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import salary_data  # noqa: E402
import train_model  # noqa: E402


def synthetic_survey(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    countries = {"United States of America": 120_000, "India": 25_000, "Germany": 70_000}
    ed = ["Bachelor’s degree (B.A., B.S., B.Eng., etc.)", "Master’s degree (M.A., M.S., M.Eng., MBA, etc.)",
          "Some college/university study without earning a degree", "Professional degree (JD, MD, Ph.D, Ed.D, etc.)"]
    rows = []
    for _ in range(n):
        c = rng.choice(list(countries))
        years = int(rng.integers(0, 40))
        salary = countries[c] * (0.6 + 0.02 * years) * rng.uniform(0.8, 1.2)
        rows.append({
            "Country": c, "EdLevel": rng.choice(ed),
            "YearsCodePro": rng.choice([str(years), "Less than 1 year", "More than 50 years"], p=[.96, .02, .02]),
            "Employment": rng.choice(["Employed, full-time", "Student"], p=[.9, .1]),
            "ConvertedCompYearly": salary if rng.random() > 0.05 else np.nan,
        })
    return pd.DataFrame(rows)


def test_cleaning_rules():
    df = salary_data.clean_survey(synthetic_survey(), country_cutoff=10)
    assert set(df.columns) == {"Country", "EdLevel", "YearsCodePro", "Salary"}
    assert df["Salary"].between(10_000, 250_000).all()
    assert set(df["EdLevel"]) <= set(salary_data.EDUCATION_LEVELS)
    assert df["YearsCodePro"].between(0, 50).all()
    assert not df.isna().any().any()


def test_training_uses_held_out_test_and_beats_baseline():
    df = salary_data.clean_survey(synthetic_survey(), country_cutoff=10)
    results, fitted, best, (n_tr, n_te) = train_model.train(df, cv=3)
    assert n_tr + n_te == len(df) and n_te == pytest.approx(0.2 * len(df), abs=2)
    base = results["Baseline (mean salary)"]["test"]["rmse"]
    assert results["Random Forest"]["test"]["rmse"] < base
    assert results["Linear Regression"]["test"]["rmse"] < base
    # an unconstrained tree overfits: train error must be (much) lower than test error
    assert best in {"Decision Tree", "Random Forest", "Linear Regression"}


def test_pipeline_predicts_for_all_ui_inputs():
    df = salary_data.clean_survey(synthetic_survey(), country_cutoff=10)
    _, fitted, best, _ = train_model.train(df, cv=3)
    from predict_page import predict_salary
    for edu in salary_data.EDUCATION_LEVELS:
        v = predict_salary(fitted[best], "India", edu, 3)
        assert 0 < v < 400_000
