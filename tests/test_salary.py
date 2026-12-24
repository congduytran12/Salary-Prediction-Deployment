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
import salary_model  # noqa: E402

COUNTRIES = {"United States": 120_000, "India": 25_000, "Germany": 70_000}
RANGE_EXP = ["<2", "2/5/2013", "6/10/2013", "11"]
RANGES = [(0, 20_000), (20_000, 40_000), (40_000, 60_000), (60_000, 80_000), (80_000, 100_000),
          (100_000, 120_000), (120_000, 140_000)]


def money(v):
    return f"${v:,.0f}"


LANG_POOL = ["Python", "JavaScript", "Java", "C#", "C++", "PHP", "Go", "Rust", "SQL"]


def synthetic_role_and_languages(year, s, rng):
    """Role answer and language answers in the style of that year."""
    langs = list(rng.choice(LANG_POOL, size=int(rng.integers(0, 5)), replace=False))
    out = {}
    if year <= 2014:
        out[s["role"]] = rng.choice(["Web Application Developer", "Server Programmer", "Embedded Application Developer"])
    elif year <= 2016:
        out[s["role"]] = rng.choice(["Full-stack web developer", "Back-end web developer", "Data scientist"])
    elif year == 2017:
        out[s["role"]] = rng.choice(["Web developer; Mobile developer", "DevOps specialist", "Other"])
    else:
        out[s["role"]] = rng.choice(["Developer, full-stack", "Developer, back-end;Data engineer", "Engineering manager"])
    kind, key = s["langs"]
    if kind == "span":  # one answer per column, several columns
        for i in range(3):
            out[key if i == 0 else f"Unnamed: {900 + i}"] = langs[i] if i < len(langs) else np.nan
    elif kind == "flags":
        for lang in LANG_POOL:
            out[key + lang] = (key + lang) if lang in langs else np.nan
    else:
        out[key] = ";".join(langs) if langs else np.nan
    return out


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
        row.update(synthetic_role_and_languages(year, s, rng))
        rows.append(row)
    return pd.DataFrame(rows)


def synthetic_survey(years=salary_data.YEARS, cutoff=10):
    return salary_data.combine([salary_data.clean_year(synthetic_raw(y), y) for y in years], cutoff)


@pytest.mark.parametrize("year", salary_data.YEARS)
def test_each_year_cleans_to_same_schema(year):
    df = salary_data.clean_year(synthetic_raw(year), year)
    assert list(df.columns) == ["Year", "Country", "EdLevel", "YearsCodePro", "Role",
                                *salary_data.LANG_COLUMNS, "Salary"]
    assert set(df["Role"]) <= set(salary_data.ROLES) and df["Role"].nunique() >= 2
    assert set(df[list(salary_data.LANG_COLUMNS)].stack()) <= {0, 1}
    assert df["Lang_Python"].sum() > 0 and df["Lang_Python"].mean() < 0.9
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
    results, fitted, best, (n_tr, n_te), interval = train_model.train(df, cv=3)
    assert n_tr + n_te == len(df) and n_te == pytest.approx(0.2 * len(df), abs=2)
    base = results["Baseline (mean salary)"]["test"]["rmse"]
    assert results["Random Forest"]["test"]["rmse"] < base
    assert results["Linear Regression"]["test"]["rmse"] < base
    assert results["Gradient Boosting"]["test"]["rmse"] < base
    assert best in {"Decision Tree", "Gradient Boosting"}  # only these two give a salary range
    assert 0.5 < interval["coverage"] <= 1 and interval["mean_width"] > 0


def test_forward_check_tests_on_latest_year_only():
    df = synthetic_survey()
    results, fitted, _, _, _ = train_model.train(df, cv=3)
    fwd = train_model.temporal_check(df, results, fitted)
    assert fwd["test_year"] == 2026
    assert fwd["n_test"] == (df["Year"] == 2026).sum()
    assert fwd["n_train"] + fwd["n_test"] == len(df)
    assert fwd["models"]["Random Forest"]["rmse"] < fwd["models"]["Baseline (mean salary)"]["rmse"]
    assert 0 < fwd["interval"]["coverage"] <= 1


def test_pipeline_predicts_for_all_ui_inputs():
    df = synthetic_survey()
    _, fitted, _, _, _ = train_model.train(df, cv=3)
    tree = salary_model.IntervalTree(fitted["Decision Tree"]).fit_intervals(df[train_model.FEATURES], df["Salary"])
    from predict_page import predict_range, predict_salary
    for edu in salary_data.EDUCATION_LEVELS:
        v = predict_salary(tree, "India", edu, 3, 2026)
        assert 0 < v < 400_000
        est, low, high = predict_range(tree, "India", edu, 3, 2026, "Data & ML", ["Python", "SQL"])
        assert salary_data.MIN_SALARY <= est <= salary_data.MAX_SALARY
        assert salary_data.MIN_SALARY <= low <= high <= salary_data.MAX_SALARY


def test_role_buckets():
    r = salary_data.clean_role
    assert r("Web Application Developer") == "Full-stack" and r("Server Programmer") == "Back-end"
    assert r("Manager of Developers or Team Leader") == "Management" and r("IT Staff / System Administrator") == "DevOps / Admin"
    assert r("Developer, back-end;Developer, front-end") == "Full-stack"
    assert r("Developer, mobile;Developer, back-end") == "Mobile"
    assert r("Data scientist;Student") == "Data & ML" and r("Mobile developer - iOS") == "Mobile"
    assert r("Developer, desktop or enterprise applications") == "Desktop / Embedded"
    assert r("Architect, software or solutions") == "Architect" and r("Other (please specify):") == "Other"
    assert r(float("nan")) == "Other"


def test_language_flags_for_each_answer_style():
    f = salary_data.language_flags
    got = f(pd.DataFrame({"l": ["Python;C++;Rust", "JavaScript;TypeScript", None]}), ("split", "l"))
    assert got["Lang_Python"].tolist() == [1, 0, 0] and got["Lang_Cpp"].tolist() == [1, 0, 0]
    assert got["Lang_TypeScript"].tolist() == [0, 1, 0] and got.sum().sum() == 4
    flags = pd.DataFrame({"Tech: C#": ["Tech: C#", None], "Tech: Go": [None, "Tech: Go"]})
    assert f(flags, ("flags", "Tech: ")).loc[:, ["Lang_CSharp", "Lang_Go"]].values.tolist() == [[1, 0], [0, 1]]
    span = pd.DataFrame({"Languages?": ["Java", None], "Unnamed: 5": ["php", "Python"], "Other": ["Go", "Go"]})
    assert f(span, ("span", "Languages?"))[["Lang_Java", "Lang_PHP", "Lang_Python", "Lang_Go"]].values.tolist() == [
        [1, 1, 0, 0], [0, 0, 1, 0]]  # the column after the span ("Other") is not part of the question


def test_interval_tree_ranges_come_from_the_leaf():
    df = synthetic_survey()
    _, fitted, _, _, _ = train_model.train(df, cv=3)
    X, y = df[train_model.FEATURES], df["Salary"]
    tree = salary_model.IntervalTree(fitted["Decision Tree"]).fit_intervals(X, y)
    low, high = tree.predict_interval(X)
    assert (low <= high).all() and np.isfinite(low).all()
    inside = ((y >= low) & (y <= high)).mean()
    assert 0.6 < inside < 0.95  # an 80% range, a bit optimistic on the rows it was built from
    pred = tree.predict(X)
    assert (low <= pred + 1e-6).mean() > 0.9 and (pred <= high + 1e-6).mean() > 0.9


def test_boosted_model_gives_ordered_ranges_around_its_estimate():
    df = synthetic_survey()
    X, y = df[train_model.FEATURES], df["Salary"]
    model = salary_model.BoostedModel(salary_model.boosting_pipeline().fit(X, y)).fit_intervals(X, y)
    low, high = model.predict_interval(X)
    assert (low <= high).all() and np.isfinite(low).all()
    assert 0.5 < ((y >= low) & (y <= high)).mean() <= 1
    assert len(model.background) == min(salary_model.BACKGROUND_ROWS, len(X))
    from predict_page import make_row, predict_range
    est, lo, hi = predict_range(model, "India", salary_data.EDUCATION_LEVELS[0], 3, 2026, "Data & ML", ["Python"])
    assert salary_data.MIN_SALARY <= est <= salary_data.MAX_SALARY and 0 < lo <= hi
    measured = model.predict_interval(make_row("India", salary_data.EDUCATION_LEVELS[0], 3, 2026, "Data & ML", ["Python"]))
    assert (lo, hi) == (float(measured[0][0]), float(measured[1][0]))  # the page shows the range that is measured


def test_the_deployed_model_follows_the_lower_cv_error_and_forward_check_uses_it():
    df = synthetic_survey()
    results, fitted, best, _, _ = train_model.train(df, cv=3)
    assert best == min(train_model.DEPLOYABLE, key=lambda k: results[k]["cv_rmse"])
    fwd = train_model.temporal_check(df, results, fitted, best)
    assert fwd["models"]["Gradient Boosting"]["rmse"] > 0 and 0 < fwd["interval"]["coverage"] <= 1


# ---- the calibrated salary range and the monotone experience effect ------------------------------------------------


def test_conformal_offset_takes_the_ceil_n_plus_1_times_coverage_th_smallest_score():
    off = salary_model.conformal_offset
    assert off(list(range(1, 11))) == 9           # n = 10, alpha = 0.2: ceil(11 * 0.8) = 9th smallest
    assert off([5, 1, 4, 2, 3, 9, 8, 7, 6, 10]) == 9  # the order of the scores does not matter
    assert off([1, 2, 3, 4]) == 4                 # n = 4: ceil(5 * 0.8) = 4th, the largest
    assert off(list(range(1, 10)), alpha=0.1) == 9  # n = 9: ceil(10 * 0.9) = 9
    assert off([-3.0, -2.0, -1.0, 0.0, 1.0]) == 1.0  # scores can be negative (the boosters were too wide)
    with pytest.raises(ValueError, match="too few"):
        off([1, 2, 3])                            # n = 3: ceil(4 * 0.8) = 4 > 3


def split_survey(seed=0):
    from sklearn.model_selection import train_test_split
    df = synthetic_survey()
    X, y = df[train_model.FEATURES], df["Salary"]
    return train_test_split(X, y, test_size=0.3, random_state=seed)


def test_the_boosted_range_holds_for_about_80_percent_of_new_rows():
    X_tr, X_te, y_tr, y_te = split_survey()
    model = salary_model.BoostedModel(salary_model.boosting_pipeline(monotone=True).fit(X_tr, y_tr)).fit_intervals(X_tr, y_tr)
    low, high = model.predict_interval(X_te)
    coverage = ((y_te >= low) & (y_te <= high)).mean()
    assert abs(coverage - 0.8) < 0.05, (coverage, len(X_te))
    assert model.calibration_rows == round(salary_model.CALIBRATION_SHARE * len(X_tr)) and np.isfinite(model.q_hat)


def test_the_range_is_the_percentile_boosters_moved_by_the_offset_and_cut_to_the_data_range():
    X_tr, X_te, y_tr, _ = split_survey(1)
    model = salary_model.BoostedModel(salary_model.boosting_pipeline().fit(X_tr, y_tr)).fit_intervals(X_tr, y_tr)
    raw_low, raw_high = model._raw_interval(X_te)
    low, high = model.predict_interval(X_te)
    lo, hi = salary_data.MIN_SALARY, salary_data.MAX_SALARY
    assert np.allclose(low, np.clip(raw_low - model.q_hat, lo, hi)) and np.allclose(high, np.clip(raw_high + model.q_hat, lo, hi))
    assert low.min() >= lo and high.max() <= hi and (low <= high).all()


def test_the_percentile_boosters_never_see_the_calibration_rows(monkeypatch):
    X_tr, _, y_tr, _ = split_survey(2)
    seen = []
    real = salary_model.boosting_pipeline

    def spy(**kwargs):
        pipeline = real(**kwargs)
        fit = pipeline.fit
        pipeline.fit = lambda X, y: (seen.append(set(X.index)), fit(X, y))[1]
        return pipeline

    monkeypatch.setattr(salary_model, "boosting_pipeline", spy)
    model = salary_model.BoostedModel(real().fit(X_tr, y_tr)).fit_intervals(X_tr, y_tr)
    assert len(seen) == 2 and seen[0] == seen[1]  # the 10th and the 90th percentile booster: the same rows
    assert len(seen[0]) == len(X_tr) - model.calibration_rows and model.calibration_rows > 0
    assert seen[0] <= set(X_tr.index)


def test_calibration_is_the_same_every_time_and_depends_on_the_seed():
    X_tr, _, y_tr, _ = split_survey(3)
    make = lambda seed: salary_model.BoostedModel(salary_model.boosting_pipeline().fit(X_tr, y_tr)).fit_intervals(X_tr, y_tr, seed=seed)  # noqa: E731
    assert make(0).q_hat == make(0).q_hat and make(0).q_hat != make(5).q_hat


def test_with_very_few_rows_nothing_is_held_out_and_the_range_is_not_moved():
    df = synthetic_survey().head(30)
    X, y = df[train_model.FEATURES], df["Salary"]
    model = salary_model.BoostedModel(salary_model.boosting_pipeline().fit(X, y)).fit_intervals(X, y)
    assert model.calibration_rows == 0 and model.q_hat == 0.0
    low, high = model.predict_interval(X)
    assert (low <= high).all()


def test_a_model_pickled_before_the_range_was_calibrated_still_works():
    X_tr, X_te, y_tr, _ = split_survey(4)
    model = salary_model.BoostedModel(salary_model.boosting_pipeline().fit(X_tr, y_tr)).fit_intervals(X_tr, y_tr)
    del model.__dict__["q_hat"], model.__dict__["calibration_rows"]  # what an old pickle has
    assert model.q_hat == 0.0 and model.calibration_rows == 0
    raw_low, raw_high = model._raw_interval(X_te)
    low, high = model.predict_interval(X_te)
    assert np.allclose(low, np.clip(raw_low, salary_data.MIN_SALARY, salary_data.MAX_SALARY))
    assert np.allclose(high, np.clip(raw_high, salary_data.MIN_SALARY, salary_data.MAX_SALARY))


def hump_survey():
    """Salaries that rise for 10 years of experience and fall afterwards, so that an unconstrained model dips."""
    df = synthetic_survey().copy()
    rng = np.random.default_rng(0)
    years = df["YearsCodePro"].to_numpy(float)
    df["YearsCodePro"] = np.round(rng.uniform(0, 30, len(df)), 0)
    years = df["YearsCodePro"].to_numpy()
    df["Salary"] = 60_000 + 3_000 * np.minimum(years, 10) - 2_500 * np.maximum(years - 10, 0) + rng.normal(0, 4_000, len(df))
    df["Salary"] = df["Salary"].clip(salary_data.MIN_SALARY, salary_data.MAX_SALARY)
    return df


def curve(model, df, rows=40):
    base = df[train_model.FEATURES].head(rows).reset_index(drop=True)
    return np.array([model.predict(base.assign(YearsCodePro=float(k))) for k in range(0, 31)])  # (31 experiences, rows)


def test_the_experience_constraint_makes_every_profile_non_decreasing_in_experience():
    df = hump_survey()
    X, y = df[train_model.FEATURES], df["Salary"]
    free = salary_model.boosting_pipeline().fit(X, y)
    fixed = salary_model.boosting_pipeline(monotone=True).fit(X, y)
    assert np.diff(curve(free, df), axis=0).min() < -1_000   # the data really pull the free model down after 10 years
    assert np.diff(curve(fixed, df), axis=0).min() >= -1e-6  # the constrained one never goes down


def test_the_percentile_boosters_follow_the_constraint_up_to_a_few_dollars():
    """scikit-learn recomputes the leaf values of a percentile (quantile loss) booster after building each tree, which
    can break the constraint a little: the dips that are left are tiny next to those of an unconstrained booster."""
    df = hump_survey()
    X, y = df[train_model.FEATURES], df["Salary"]
    model = salary_model.BoostedModel(salary_model.boosting_pipeline(monotone=True).fit(X, y)).fit_intervals(X, y)
    assert model.low_model.named_steps["model"].monotonic_cst == salary_model.MONOTONE
    assert model.high_model.named_steps["model"].monotonic_cst == salary_model.MONOTONE

    def largest_drop(booster):
        return -np.diff(curve(booster, df), axis=0).min()

    free = [salary_model.boosting_pipeline(loss="quantile", quantile=q, **salary_model.QUANTILE_PARAMS).fit(X, y) for q in (0.1, 0.9)]
    worst_free = max(largest_drop(b) for b in free)
    assert worst_free > 1_000
    for booster in (model.low_model, model.high_model):
        assert largest_drop(booster) < 100 and largest_drop(booster) < 0.05 * worst_free


def test_the_deployed_boosting_candidate_is_the_constrained_one():
    df = synthetic_survey()
    _, fitted, _, _, _ = train_model.train(df, cv=3)
    assert fitted["Gradient Boosting"].named_steps["model"].monotonic_cst == salary_model.MONOTONE


class FixedRangeModel:
    """Misses every second row by exactly 1 dollar: low = y + 1 there, low = y - 1 elsewhere (width 2 everywhere)."""

    def __init__(self, y):
        self.low = np.where(np.arange(len(y)) % 2 == 0, y - 1.0, y + 1.0)

    def predict_interval(self, X):
        return self.low, self.low + 2.0


def test_interval_scores_report_coverage_width_interval_score_and_the_groups():
    n = 240
    X = pd.DataFrame({"Year": np.where(np.arange(n) < 120, 2020, 2021), "Country": np.where(np.arange(n) % 4 < 2, "A", "B"),
                      "YearsCodePro": np.arange(n) % 11})
    y = np.full(n, 100.0)
    s = train_model.interval_scores(FixedRangeModel(y), X, y)
    assert s["coverage"] == 0.5 and s["mean_width"] == 2.0 and s["median_width"] == 2.0 and s["n"] == n
    assert s["interval_score"] == pytest.approx(7.0)  # covered rows: 2; missed rows: 2 + (2 / 0.2) * 1 = 12; mean of the two
    assert set(s["by_country"]) == {"A", "B"} and set(s["by_year"]) == {"2020", "2021"}
    assert s["by_year"]["2020"]["n"] == 120 and s["by_year"]["2020"]["coverage"] == 0.5
    assert sum(g["n"] for g in s["by_experience"].values()) == n  # 0-2, 3-5 and 6-10 years cover 0..10
    assert "offset" not in s  # a model without calibration reports none
    assert "by_year" not in train_model.interval_scores(FixedRangeModel(y), X, y, breakdown=False)


def test_small_groups_are_left_out_of_the_breakdown():
    n = 100
    X = pd.DataFrame({"Year": [2020] * 90 + [2021] * 10, "Country": ["A"] * n, "YearsCodePro": [4.0] * n})
    y = np.full(n, 100.0)
    s = train_model.interval_scores(FixedRangeModel(y), X, y)
    assert set(s["by_year"]) == {"2020"} and set(s["by_experience"]) == {"3-5 years"}


def test_training_reports_the_calibration_of_the_deployed_range():
    df = synthetic_survey()
    _, _, best, _, interval = train_model.train(df, cv=3)
    if best == "Gradient Boosting":
        assert interval["calibration_rows"] > 0 and np.isfinite(interval["offset"])
    assert {"coverage", "mean_width", "median_width", "interval_score", "by_experience", "by_country", "by_year"} <= set(interval)


class DipModel:
    """At 6 years the estimate is 1,500 lower than the straight line, at 10 years the low end is 2,000 lower."""

    def predict(self, X):
        years = X["YearsCodePro"].to_numpy(float)
        return 1_000 * years - 1_500 * (years == 6)

    def predict_interval(self, X):
        years = X["YearsCodePro"].to_numpy(float)
        return 900 * years - 2_000 * (years == 10), 1_100 * years


def test_experience_check_measures_the_largest_fall_between_neighbouring_years():
    X = pd.DataFrame({"Year": [2020] * 50, "Country": ["A"] * 50, "YearsCodePro": np.arange(50) % 7.0})
    check = train_model.experience_check(DipModel(), X, rows=20)
    assert check["profiles"] == 20
    assert check["estimate_largest_fall"] == 500.0   # 5 -> 6 years: 5,000 -> 4,500
    assert check["low_largest_fall"] == 1_100.0      # 9 -> 10 years: 8,100 -> 7,000
    assert check["high_largest_fall"] == 0.0


def test_experience_check_is_zero_for_a_monotone_model():
    class Rising:
        def predict(self, X):
            return 100.0 * X["YearsCodePro"].to_numpy(float)

        def predict_interval(self, X):
            return 90.0 * X["YearsCodePro"].to_numpy(float), 110.0 * X["YearsCodePro"].to_numpy(float)

    X = pd.DataFrame({"YearsCodePro": np.arange(30) % 7.0})
    assert train_model.experience_check(Rising(), X) == {"profiles": 30, "estimate_largest_fall": 0.0,
                                                         "low_largest_fall": 0.0, "high_largest_fall": 0.0}


class FixedAnswer:
    """A model that gives one estimate and one range, whatever the profile."""

    def __init__(self, estimate, low, high):
        self.estimate, self.low, self.high = estimate, low, high

    def predict(self, X):
        return np.full(len(X), float(self.estimate))

    def predict_interval(self, X):
        return np.full(len(X), float(self.low)), np.full(len(X), float(self.high))


PROFILE = ("India", salary_data.EDUCATION_LEVELS[0], 3, 2026)


def test_the_page_shows_the_range_that_was_measured_and_does_not_stretch_it_to_the_estimate():
    from predict_page import predict_range
    est, low, high = predict_range(FixedAnswer(120_000, 50_000, 90_000), *PROFILE)
    assert (est, low, high) == (120_000, 50_000, 90_000)  # the estimate lies above the range: the range stays as measured
    est, low, high = predict_range(FixedAnswer(30_000, 50_000, 90_000), *PROFILE)
    assert (est, low, high) == (30_000, 50_000, 90_000)


def test_the_estimate_and_the_range_stay_within_the_salaries_of_the_survey():
    from predict_page import experience_curve, predict_range, predict_salary
    lo, hi = salary_data.MIN_SALARY, salary_data.MAX_SALARY
    assert predict_range(FixedAnswer(-5_000, 2_000, 400_000), *PROFILE) == (lo, lo, hi)
    assert predict_range(FixedAnswer(900_000, 100_000, 200_000), *PROFILE)[0] == hi
    assert predict_salary(FixedAnswer(-5_000, 0, 0), *PROFILE) == lo and predict_salary(FixedAnswer(900_000, 0, 0), *PROFILE) == hi
    curve = experience_curve(FixedAnswer(900_000, 0, 0), "India", salary_data.EDUCATION_LEVELS[0], 2026)
    assert (curve == hi).all() and len(curve) == 31


def test_each_model_reports_which_promises_it_keeps():
    from sklearn.tree import DecisionTreeRegressor
    X_tr, _, y_tr, _ = split_survey(5)
    tree = salary_model.IntervalTree(train_model.make_pipeline(DecisionTreeRegressor(min_samples_leaf=30, random_state=0)).fit(X_tr, y_tr))
    assert not tree.fit_intervals(X_tr, y_tr).calibrated and not tree.monotone_in_experience  # the fallback keeps neither
    boosted = salary_model.BoostedModel(salary_model.boosting_pipeline(monotone=True).fit(X_tr, y_tr)).fit_intervals(X_tr, y_tr)
    assert boosted.calibrated and boosted.monotone_in_experience and train_model.missing_guarantees(boosted) == []
    free = salary_model.BoostedModel(salary_model.boosting_pipeline().fit(X_tr, y_tr)).fit_intervals(X_tr, y_tr)
    assert free.calibrated and not free.monotone_in_experience
    assert train_model.missing_guarantees(free) == ["an estimate that never falls with more years of experience"]
    assert len(train_model.missing_guarantees(tree)) == 2
    del boosted.__dict__["q_hat"], boosted.__dict__["calibration_rows"]  # what a model saved before the calibration has
    assert not boosted.calibrated and boosted.monotone_in_experience
    few = X_tr.head(30)
    small = salary_model.BoostedModel(salary_model.boosting_pipeline().fit(few, y_tr.head(30))).fit_intervals(few, y_tr.head(30))
    assert small.calibration_rows == 0 and not small.calibrated  # too few rows to hold any out


def test_the_range_sentence_promises_80_percent_only_for_a_calibrated_range():
    import types
    from predict_page import range_text
    text = range_text(types.SimpleNamespace(calibrated=True), 40_000, 90_000, 0.801)
    assert "$40,000" in text and "$90,000" in text and "built to contain the real salary of about 80%" in text
    assert "held for 80% of them" in text
    for model in (types.SimpleNamespace(calibrated=False), object()):  # the decision tree; a model without the flag
        text = range_text(model, 40_000, 90_000, 0.712)
        assert "built to contain" not in text and "not calibrated" in text and "well below 80%" in text
        assert "held for 71% of them" in text
    assert "held for" not in range_text(types.SimpleNamespace(calibrated=True), 1, 2)  # nothing measured: nothing claimed


def test_experience_bands_leave_no_gap_between_them():
    values = np.array([0, 0.5, 1, 2, 2.5, 3, 5, 5.5, 6, 10, 10.5, 11, 20, 20.5, 21, 35, 50], dtype=float)
    X = pd.DataFrame({"Year": 2020, "Country": "A", "YearsCodePro": np.tile(values, 10)})
    y = np.full(len(X), 100.0)
    groups = train_model.interval_scores(FixedRangeModel(y), X, y)["by_experience"]
    assert sum(g["n"] for g in groups.values()) == len(X)  # 2.5, 5.5, 10.5 and 20.5 belong to a band too
    assert [g["n"] for g in groups.values()] == [50, 30, 30, 30, 30]
