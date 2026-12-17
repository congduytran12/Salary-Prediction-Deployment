"""Data loading and cleaning shared by the notebook, the explore page and training."""
import pandas as pd

DATA_PATH = "data_2023/survey_results_public.csv"
COUNTRY_CUTOFF = 400
MIN_SALARY, MAX_SALARY = 10_000, 250_000
EDUCATION_LEVELS = (
    "Less than a Bachelors",
    "Bachelor’s degree",
    "Master’s degree",
    "Post grad",
)


def shorten_categories(categories, cutoff):
    """Map every category with fewer than `cutoff` rows to 'Other'."""
    return {name: (name if count >= cutoff else "Other") for name, count in categories.items()}


def clean_experience(x):
    if x == "More than 50 years":
        return 50.0
    if x == "Less than 1 year":
        return 0.5
    return float(x)


def clean_education(x):
    if "Bachelor’s degree" in x:
        return "Bachelor’s degree"
    if "Master’s degree" in x:
        return "Master’s degree"
    if "Professional degree" in x or "Other doctoral" in x:
        return "Post grad"
    return "Less than a Bachelors"


def clean_survey(df, country_cutoff=COUNTRY_CUTOFF):
    """Return a frame with Country, EdLevel, YearsCodePro, Salary (full-time, 10k-250k USD)."""
    df = df[["Country", "EdLevel", "YearsCodePro", "Employment", "ConvertedCompYearly"]]
    df = df.dropna()
    df = df[df["Employment"] == "Employed, full-time"].drop(columns="Employment")
    df = df.rename(columns={"ConvertedCompYearly": "Salary"})
    df = df[(df["Salary"] >= MIN_SALARY) & (df["Salary"] <= MAX_SALARY)].copy()
    country_map = shorten_categories(df["Country"].value_counts(), country_cutoff)
    df["Country"] = df["Country"].map(country_map)
    df = df[df["Country"] != "Other"].copy()
    df["YearsCodePro"] = df["YearsCodePro"].apply(clean_experience)
    df["EdLevel"] = df["EdLevel"].apply(clean_education)
    return df.reset_index(drop=True)


def load_survey(path=DATA_PATH):
    return clean_survey(pd.read_csv(path, usecols=[
        "Country", "EdLevel", "YearsCodePro", "Employment", "ConvertedCompYearly"]))
