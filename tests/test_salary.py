"""Tests run on small synthetic surveys in each year's real column layout (no download needed)."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import salary_data  # noqa: E402
import train_model  # noqa: E402

COUNTRIES = {"United States of America": 120_000, "India": 25_000, "Germany": 70_000}


def synthetic_raw(year, n=900, seed=0):
    """Raw frame shaped like that year's survey (column names, apostrophes, Employment)."""
    rng = np.random.default_rng(seed + year)
    s = salary_data.SCHEMA[year]
    apos = "'" if year == 2026 else "’"
    ed = [f"Bachelor{apos}s degree (B.A., B.S., B.Eng., etc.)", f"Master{apos}s degree (M.A., M.S., M.Eng., MBA, etc.)",
          "Some college/university study without earning a degree", "Professional degree (JD, MD, Ph.D, Ed.D, etc.)"]
    rows = []
    for _ in range(n):
        c = rng.choice(list(COUNTRIES))
        yrs = int(rng.integers(0, 40))
        salary = COUNTRIES[c] * (0.6 + 0.02 * yrs) * (1 + 0.03 * (year - 2022)) * rng.uniform(0.8, 1.2)
        exp = float(yrs) if s["exp"] == "WorkExp" else rng.choice(
            [str(yrs), "Less than 1 year", "More than 50 years"], p=[.96, .02, .02])
        rows.append({
            "Country": c, s["edu"]: rng.choice(ed), s["exp"]: exp,
            "Employment": rng.choice([s["full_time"], "Student"], p=[.9, .1]),
            "ConvertedCompYearly": salary if rng.random() > 0.05 else np.nan,
        })
    return pd.DataFrame(rows)


def synthetic_survey(years=salary_data.YEARS, cutoff=10):
    return salary_data.combine([salary_data.clean_year(synthetic_raw(y), y) for y in years], cutoff)


@pytest.mark.parametrize("year", salary_data.YEARS)
def test_each_year_cleans_to_same_schema(year):
    df = salary_data.clean_year(synthetic_raw(year), year)
    assert list(df.columns) == ["Year", "Country", "EdLevel", "YearsCodePro", "Salary"]
    assert (df["Year"] == year).all() and len(df) > 300
    assert df["Salary"].between(10_000, 250_000).all()
    assert set(df["EdLevel"]) <= set(salary_data.EDUCATION_LEVELS)
    assert "Master’s degree" in set(df["EdLevel"])  # incl. 2026's straight apostrophe
    assert df["YearsCodePro"].between(0, 50).all()
    assert not df.isna().any().any()


def test_load_survey_reads_files_per_year(tmp_path):
    for y in (2022, 2025, 2026):
        synthetic_raw(y).assign(Other=1).to_csv(salary_data.data_path(y, tmp_path), index=False)
    assert salary_data.available_years(tmp_path) == [2022, 2025, 2026]
    df = salary_data.load_survey(tmp_path, country_cutoff=10)
    assert sorted(df["Year"].unique()) == [2022, 2025, 2026]
    with pytest.raises(FileNotFoundError):
        salary_data.load_survey(tmp_path / "missing")


def test_training_uses_held_out_test_and_beats_baseline():
    df = synthetic_survey()
    results, fitted, best, (n_tr, n_te) = train_model.train(df, cv=3)
    assert n_tr + n_te == len(df) and n_te == pytest.approx(0.2 * len(df), abs=2)
    base = results["Baseline (mean salary)"]["test"]["rmse"]
    assert results["Random Forest"]["test"]["rmse"] < base
    assert results["Linear Regression"]["test"]["rmse"] < base
    assert best in {"Decision Tree", "Random Forest", "Linear Regression"}


def test_forward_check_tests_on_latest_year_only():
    df = synthetic_survey()
    results, fitted, _, _ = train_model.train(df, cv=3)
    fwd = train_model.temporal_check(df, results, fitted)
    assert fwd["test_year"] == 2026
    assert fwd["n_test"] == (df["Year"] == 2026).sum()
    assert fwd["n_train"] + fwd["n_test"] == len(df)
    assert fwd["models"]["Random Forest"]["rmse"] < fwd["models"]["Baseline (mean salary)"]["rmse"]


def test_pipeline_predicts_for_all_ui_inputs():
    df = synthetic_survey()
    _, fitted, best, _ = train_model.train(df, cv=3)
    from predict_page import predict_salary
    for edu in salary_data.EDUCATION_LEVELS:
        v = predict_salary(fitted[best], "India", edu, 3, 2026)
        assert 0 < v < 400_000
