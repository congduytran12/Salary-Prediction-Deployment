"""Data loading and cleaning for the Stack Overflow Developer Survey, 2022-2026.

The survey changed its schema over the years:
  2022-2024: EdLevel, YearsCodePro, Employment == "Employed, full-time"
  2025-2026: EdLevel (2025) / Education (2026), WorkExp (years of professional work),
             Employment == "Employed"
Everything is mapped onto Year, Country, EdLevel, YearsCodePro, Salary (USD per year).
"""
import os

import pandas as pd

YEARS = (2022, 2023, 2024, 2025, 2026)
DATA_DIR = "data"
COUNTRY_CUTOFF = 1000  # pooled over all years; rarer countries are dropped
MIN_SALARY, MAX_SALARY = 10_000, 250_000
EDUCATION_LEVELS = (
    "Less than a Bachelors",
    "Bachelor’s degree",
    "Master’s degree",
    "Post grad",
)

# per-year column names and the Employment value that means "employed full-time"
SCHEMA = {
    2022: dict(edu="EdLevel", exp="YearsCodePro", full_time="Employed, full-time"),
    2023: dict(edu="EdLevel", exp="YearsCodePro", full_time="Employed, full-time"),
    2024: dict(edu="EdLevel", exp="YearsCodePro", full_time="Employed, full-time"),
    2025: dict(edu="EdLevel", exp="WorkExp", full_time="Employed"),
    2026: dict(edu="Education", exp="WorkExp", full_time="Employed"),
}


def data_path(year, data_dir=DATA_DIR):
    return os.path.join(data_dir, f"survey_results_{year}.csv")


def available_years(data_dir=DATA_DIR):
    return [y for y in YEARS if os.path.exists(data_path(y, data_dir))]


def shorten_categories(categories, cutoff):
    """Map every category with fewer than `cutoff` rows to 'Other'."""
    return {name: (name if count >= cutoff else "Other") for name, count in categories.items()}


def clean_experience(x):
    if x == "More than 50 years":
        return 50.0
    if x == "Less than 1 year":
        return 0.5
    return min(float(x), 50.0)


def clean_education(x):
    x = x.replace("'", "’")  # 2026 uses a straight apostrophe
    if "Bachelor’s degree" in x:
        return "Bachelor’s degree"
    if "Master’s degree" in x:
        return "Master’s degree"
    if "Professional degree" in x or "Other doctoral" in x:
        return "Post grad"
    return "Less than a Bachelors"


def clean_year(raw, year):
    """Select, rename and filter one year's raw survey frame."""
    s = SCHEMA[year]
    df = raw[["Country", s["edu"], s["exp"], "Employment", "ConvertedCompYearly"]].copy()
    df.columns = ["Country", "EdLevel", "YearsCodePro", "Employment", "Salary"]
    df = df.dropna()
    df = df[df["Employment"] == s["full_time"]].drop(columns="Employment")
    df = df[(df["Salary"] >= MIN_SALARY) & (df["Salary"] <= MAX_SALARY)].copy()
    df["YearsCodePro"] = df["YearsCodePro"].apply(clean_experience)
    df["EdLevel"] = df["EdLevel"].apply(clean_education)
    df.insert(0, "Year", year)
    return df


def combine(frames, country_cutoff=COUNTRY_CUTOFF):
    """Concatenate cleaned yearly frames and drop rare countries."""
    df = pd.concat(frames, ignore_index=True)
    country_map = shorten_categories(df["Country"].value_counts(), country_cutoff)
    df["Country"] = df["Country"].map(country_map)
    return df[df["Country"] != "Other"].reset_index(drop=True)


def read_year(year, data_dir=DATA_DIR):
    s = SCHEMA[year]
    cols = ["Country", s["edu"], s["exp"], "Employment", "ConvertedCompYearly"]
    return pd.read_csv(data_path(year, data_dir), usecols=cols, low_memory=False)


def load_survey(data_dir=DATA_DIR, years=None, country_cutoff=COUNTRY_CUTOFF):
    years = list(years) if years else available_years(data_dir)
    if not years:
        raise FileNotFoundError(f"No survey_results_<year>.csv files found in {data_dir}/ "
                                "(run `python download_data.py`)")
    return combine([clean_year(read_year(y, data_dir), y) for y in years], country_cutoff)
