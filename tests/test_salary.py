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

COUNTRIES = {"United States": 120_000, "India": 25_000, "Germany": 70_000}
RANGE_EXP = ["<2", "2/5/2013", "6/10/2013", "11"]
RANGES = [(0, 20_000), (20_000, 40_000), (40_000, 60_000), (60_000, 80_000), (80_000, 100_000),
          (100_000, 120_000), (120_000, 140_000)]


def money(v):
    return f"${v:,.0f}"


def synthetic_raw(year, n=900, seed=0):
    """Raw frame shaped like that year's survey (column names, answer styles, employment)."""
    rng = np.random.default_rng(seed + year)
    s = salary_data.SCHEMA[year]
    apos = "'" if year in (2017, 2026) else "’"
    ed = [f"Bachelor{apos}s degree (B.A., B.S., B.Eng., etc.)", f"Master{apos}s degree (M.A., M.S., M.Eng., MBA, etc.)",
          "Some college/university study without earning a degree", "Professional degree (JD, MD, Ph.D, Ed.D, etc.)"]
    rows = []
    for _ in range(n):
        c = rng.choice(list(COUNTRIES))
        yrs = int(rng.integers(0, 40))
        salary = COUNTRIES[c] * (0.6 + 0.02 * yrs) * (1 + 0.03 * (year - 2022)) * rng.uniform(0.8, 1.2)
        row = {s["country"]: c}
        if year <= 2014:
            row[s["exp"]] = rng.choice(RANGE_EXP)
            lo, hi = RANGES[min(int(salary // 20_000), len(RANGES) - 1)]
            row[s["salary"]] = f"{money(lo)} - {money(hi)}" if lo else "<$20,000"
            row[s["occupation"]] = rng.choice(["Web Application Developer", "Student"], p=[.9, .1])
        elif year <= 2016:
            row[s["exp"]] = rng.choice(["Less than 1 year", "2 - 5 years", "6 - 10 years", "11+ years"])
            lo, hi = RANGES[min(int(salary // 20_000), len(RANGES) - 1)]
            row[s["salary"]] = f"{money(lo)} - {money(hi)}" if lo else "Less than $20,000"
            row[s["employment"]] = rng.choice([s["full_time"], "I'm a student"], p=[.9, .1])
            if year == 2015:
                flags = rng.choice(s["edu"][:3])
                for col in s["edu"]:
                    row[col] = col if col == flags else np.nan
            else:
                row[s["edu"]] = rng.choice(["B.S. in Computer Science (or related field)",
                                            "I'm self-taught", "Masters Degree in Computer Science (or related field)",
                                            "I'm self-taught; PhD in Computer Science (or related field)"])
        else:
            if year == 2017:
                row[s["exp"]] = rng.choice([f"{yrs} to {yrs + 1} years", "Less than a year", "20 or more years"])
            elif year == 2018:
                row[s["exp"]] = rng.choice(["0-2 years", "3-5 years", "30 or more years"])
            elif s["exp"] == "WorkExp":
                row[s["exp"]] = float(yrs)
            else:
                row[s["exp"]] = rng.choice([str(yrs), "Less than 1 year", "More than 50 years"], p=[.96, .02, .02])
            row[s["edu"]] = rng.choice(ed)
            row[s["employment"]] = rng.choice([s["full_time"], "Student"], p=[.9, .1])
            row[s["salary"]] = salary if rng.random() > 0.05 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def synthetic_survey(years=salary_data.YEARS, cutoff=10):
    return salary_data.combine([salary_data.clean_year(synthetic_raw(y), y) for y in years], cutoff)


@pytest.mark.parametrize("year", salary_data.YEARS)
def test_each_year_cleans_to_same_schema(year):
    df = salary_data.clean_year(synthetic_raw(year), year)
    assert list(df.columns) == ["Year", "Country", "EdLevel", "YearsCodePro", "Salary"]
    assert (df["Year"] == year).all() and len(df) > 250
    assert df["Salary"].between(10_000, 250_000).all()
    allowed = set(salary_data.EDUCATION_LEVELS) | {salary_data.NOT_REPORTED}
    assert set(df["EdLevel"]) <= allowed
    if year <= 2014:
        assert set(df["EdLevel"]) == {salary_data.NOT_REPORTED}
    elif year >= 2017:
        assert "Master’s degree" in set(df["EdLevel"])  # incl. straight apostrophes
    assert df["YearsCodePro"].between(0, 50).all()
    assert set(df["Country"]) <= {"United States of America", "India", "Germany"}
    assert not df.isna().any().any()


def test_old_survey_answers_are_decoded():
    f = salary_data.clean_experience
    assert f("<2", 2011) == 1.0 and f("11", 2012) == 13.0 and f("11", 2022) == 11.0
    assert f("2/5/2013") == 3.5 and f("6/10/2014") == 8.0       # dates made by a spreadsheet
    assert f("41310") == 3.5 and f("41435") == 8.0 and f("40944") == 3.5 and f("41070") == 8.0
    assert f("11+ years") == 13.0 and f("1 - 2 years") == 1.5 and f("Less than 1 year") == 0.5
    assert f("3 to 4 years") == 3.5 and f("0-2 years") == 1.0 and f("30 or more years") == 30.0
    assert f("More than 50 years") == 50.0 and f("7") == 7.0 and f("60") == 50.0
    p = salary_data.parse_salary_range
    assert p("$40,000 - $60,000") == 50_000 and p("<$20,000") == 10_000
    assert p("More than $160,000") == 200_000 and p(">$140,000") == 175_000
    assert all(np.isnan(p(v)) for v in ("Rather not say", "Student / Unemployed", "Unemployed", "Much more than $200,000"))


def test_country_names_are_unified_and_regions_dropped():
    c = salary_data.clean_country
    assert c("United States") == c("United States of America") == "United States of America"
    assert c("Korea South") == c("Republic of Korea") == "South Korea"
    assert c("Macedonia") == c("The former Yugoslav Republic of Macedonia") == "Republic of North Macedonia"
    assert c("Other Europe") is None and c("I prefer not to say") is None and c("Germany") == "Germany"


def test_education_levels_from_each_style_of_answer():
    e = salary_data.clean_education
    assert e("Doctoral degree") == "Post grad" and e("Other doctoral degree (Ph.D, Ed.D., etc.)") == "Post grad"
    assert e("Master's degree") == "Master’s degree" and e("Associate degree") == "Less than a Bachelors"
    assert e("Post grad") == "Post grad"
    s2016 = pd.Series(["I'm self-taught; PhD in Computer Science (or related field)",
                       "B.S. in Computer Science (or related field); Masters Degree in Computer Science (or related field)",
                       "I'm self-taught", np.nan])
    got = salary_data.education_2016(s2016)
    assert list(got[:3]) == ["Post grad", "Master’s degree", "Less than a Bachelors"]
    assert pd.isna(got[3])


def test_load_survey_reads_files_per_year(tmp_path):
    for y in (2012, 2015, 2026):
        synthetic_raw(y).assign(Other=1).to_csv(salary_data.data_path(y, tmp_path), index=False)
    assert salary_data.available_years(tmp_path) == [2012, 2015, 2026]
    df = salary_data.load_survey(tmp_path, years=[2026], country_cutoff=10)
    assert sorted(df["Year"].unique()) == [2026]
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
