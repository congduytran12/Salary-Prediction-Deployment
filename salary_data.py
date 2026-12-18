"""Data loading and cleaning for the Stack Overflow Developer Survey, 2011-2026.

Everything is mapped onto Year, Country, EdLevel, YearsCodePro and Salary (USD per year).
The survey changed its layout a lot, so each year has an entry in SCHEMA:

  2011-2014  salary and experience are answer ranges (the experience ranges were mangled by
             a spreadsheet into dates); no education and no employment-status question
  2015-2016  salary and experience are ranges; education only as "which training did you have"
             (a degree in computer science), employment status exists
  2017-2021  numeric salary in USD (ConvertedSalary / ConvertedComp), experience in ranges
             (2017, 2018) or years (2019-2021)
  2022-2026  ConvertedCompYearly; 2025-2026 use WorkExp and a shorter Employment value

Ranges are replaced by their midpoint (open ends: "less than X" -> X/2, "more than X" -> 1.25 X;
experience "11+" -> 13). That makes the salaries of 2011-2016 less precise than later ones.
"""
import os
import re
from datetime import datetime, timedelta

import pandas as pd

YEARS = tuple(range(2011, 2027))
DATA_DIR = "data"
COUNTRY_CUTOFF = 1000  # pooled over all years; rarer countries are dropped
MIN_SALARY, MAX_SALARY = 10_000, 250_000
EDUCATION_LEVELS = (
    "Less than a Bachelors",
    "Bachelor’s degree",
    "Master’s degree",
    "Post grad",
)
NOT_REPORTED = "Not reported"  # education of 2011-2014 (no such question); never offered in the app

_Q_EXP = "How many years of IT/Programming experience do you have?"
_Q_SALARY = "Including bonus, what is your annual compensation in USD?"
_Q_OCC = "Which of the following best describes your occupation?"


def _legacy(country):
    return dict(country=country, edu=None, exp=_Q_EXP, salary=_Q_SALARY, employment=None,
                full_time=None, occupation=_Q_OCC, skiprows=[1])


def _numeric(edu, exp, salary, employment="Employment", full_time="Employed full-time"):
    return dict(country="Country", edu=edu, exp=exp, salary=salary, employment=employment,
                full_time=full_time, occupation=None, skiprows=None)


# raw column names per year (edu is a column, or a tuple of 0/1 flag columns for 2015)
SCHEMA = {
    2011: _legacy("What Country or Region do you live in?"),
    2012: _legacy("What Country or Region do you live in?"),
    2013: _legacy("What Country or Region do you live in?"),
    2014: _legacy("What Country do you live in?"),
    2015: dict(country="Country", exp="Years IT / Programming Experience", salary="Compensation",
               employment="Employment Status", full_time="Employed full-time", occupation=None,
               edu=("Training & Education: BS in CS", "Training & Education: Masters in CS",
                    "Training & Education: PhD in CS", "Training & Education: Some college, but no CS degree",
                    "Training & Education: No formal training", "Training & Education: On the job"),
               skiprows=None, header=1),
    2016: dict(country="country", exp="experience_range", salary="salary_range", edu="education",
               employment="employment_status", full_time="Employed full-time", occupation=None, skiprows=None),
    2017: _numeric("FormalEducation", "YearsCodedJob", "Salary", "EmploymentStatus"),
    2018: _numeric("FormalEducation", "YearsCodingProf", "ConvertedSalary"),
    2019: _numeric("EdLevel", "YearsCodePro", "ConvertedComp"),
    2020: _numeric("EdLevel", "YearsCodePro", "ConvertedComp"),
    2021: _numeric("EdLevel", "YearsCodePro", "ConvertedCompYearly"),
    2022: _numeric("EdLevel", "YearsCodePro", "ConvertedCompYearly", full_time="Employed, full-time"),
    2023: _numeric("EdLevel", "YearsCodePro", "ConvertedCompYearly", full_time="Employed, full-time"),
    2024: _numeric("EdLevel", "YearsCodePro", "ConvertedCompYearly", full_time="Employed, full-time"),
    2025: _numeric("EdLevel", "WorkExp", "ConvertedCompYearly", full_time="Employed"),
    2026: _numeric("Education", "WorkExp", "ConvertedCompYearly", full_time="Employed"),
}

# Country names differ between years (and sometimes inside one year); map them to one name.
COUNTRY_ALIASES = {
    "United States": "United States of America",
    "United Kingdom": "United Kingdom of Great Britain and Northern Ireland",
    "Iran": "Iran, Islamic Republic of...",
    "Russia": "Russian Federation",
    "Vietnam": "Viet Nam",
    "Korea South": "South Korea",
    "Republic of Korea": "South Korea",
    "Korea North": "North Korea",
    "Democratic People's Republic of Korea": "North Korea",
    "Hong Kong": "Hong Kong (S.A.R.)",
    "Slovak Republic": "Slovakia",
    "Venezuela": "Venezuela, Bolivarian Republic of...",
    "Macedonia": "Republic of North Macedonia",
    "Macedonia [FYROM]": "Republic of North Macedonia",
    "The former Yugoslav Republic of Macedonia": "Republic of North Macedonia",
    "Bosnia Herzegovina": "Bosnia and Herzegovina",
    "Bosnia-Herzegovina": "Bosnia and Herzegovina",
    "Moldavia": "Moldova",
    "Republic of Moldova": "Moldova",
    "Ireland {Republic}": "Ireland",
    "Syria": "Syrian Arab Republic",
    "Myanmar, {Burma}": "Myanmar",
    "Myanmar [Burma]": "Myanmar",
    "Tanzania": "United Republic of Tanzania",
    "Azerbaidjan": "Azerbaijan",
    "Laos": "Lao People's Democratic Republic",
    "Libya": "Libyan Arab Jamahiriya",
    "Ivory Coast": "Côte d'Ivoire",
    "Ivory Coast (Cote D'Ivoire)": "Côte d'Ivoire",
    "Trinidad & Tobago": "Trinidad and Tobago",
}
# answers that are not a country (regions, "prefer not to say", ...)
NOT_A_COUNTRY = {
    "Other Europe", "Other Asia", "South America", "Middle East", "Australasia", "Africa",
    "Other Country (Not Listed Above)", "I prefer not to say", "North America (Other)",
    "Central America", "Other (please specify)", "Other", "Nomadic",
}


def data_path(year, data_dir=DATA_DIR):
    return os.path.join(data_dir, f"survey_results_{year}.csv")


def available_years(data_dir=DATA_DIR):
    return [y for y in YEARS if os.path.exists(data_path(y, data_dir))]


def shorten_categories(categories, cutoff):
    """Map every category with fewer than `cutoff` rows to 'Other'."""
    return {name: (name if count >= cutoff else "Other") for name, count in categories.items()}


def clean_country(x):
    x = str(x).strip()
    if x in NOT_A_COUNTRY:
        return None
    return COUNTRY_ALIASES.get(x, x)


# ---- experience -------------------------------------------------------------------------

def _excel_date(x):
    """A spreadsheet turned the range '2 - 5' into the date 2 May (or 5 Feb); undo that."""
    s = str(x).strip()
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/\d{4}", s)
    if m:
        return int(m.group(1)), int(m.group(2))
    if re.fullmatch(r"\d{5}", s):  # Excel serial number
        d = datetime(1899, 12, 30) + timedelta(days=int(s))
        return d.month, d.day
    return None


def clean_experience(x, year=None):
    """Years of professional experience as a number (range -> midpoint, capped at 50)."""
    s = str(x).strip()
    if year is not None and year <= 2014 and s == "11":  # the old "11+" answer
        s = "11+"
    low = s.lower()
    if low in ("more than 50 years", "50+"):
        return 50.0
    if low.startswith("less than") or low == "<2":
        return 1.0 if low == "<2" else 0.5
    date = _excel_date(s)
    if date:
        return (date[0] + date[1]) / 2
    m = re.fullmatch(r"(\d+)\+(?: years)?", low)
    if m:
        return min(float(m.group(1)) + 2, 50.0)
    m = re.fullmatch(r"(\d+) or more years", low)
    if m:
        return min(float(m.group(1)), 50.0)
    m = re.fullmatch(r"(\d+)\s*(?:to|-)\s*(\d+) years", low)
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2
    return min(float(s), 50.0)


# ---- salary -----------------------------------------------------------------------------

def parse_salary_range(x):
    """Midpoint (USD) of an answer such as '$40,000 - $60,000'; NaN if it has no amount."""
    s = str(x).replace("$", "").replace(",", "").strip().lower()
    m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", s)
    if m:
        return (float(m.group(1)) + float(m.group(2))) / 2
    m = re.fullmatch(r"(?:<|less than )\s*(\d+)", s)
    if m:
        return float(m.group(1)) / 2
    m = re.fullmatch(r"(?:>|more than )\s*(\d+)", s)
    if m:
        return float(m.group(1)) * 1.25
    return float("nan")


# ---- education --------------------------------------------------------------------------

def clean_education(x):
    if x in EDUCATION_LEVELS:  # already a level (2015-2016 are derived from the training answers)
        return x
    x = x.replace("'", "’")  # 2017 and 2026 use a straight apostrophe
    if "Bachelor’s degree" in x:
        return "Bachelor’s degree"
    if "Master’s degree" in x:
        return "Master’s degree"
    if "Professional degree" in x or "doctoral" in x.lower():
        return "Post grad"
    return "Less than a Bachelors"


def _drop_unanswered_education(s):
    return s.where(~s.isin(["I prefer not to answer", "Something else"]))


def education_2015(raw, cols):
    """2015 asks how people were trained; only a computer-science degree tells us the level."""
    ph, ms, bs = cols[2], cols[1], cols[0]
    answered = raw[list(cols)].notna().any(axis=1)
    out = pd.Series("Less than a Bachelors", index=raw.index)
    out[raw[bs].notna()] = "Bachelor’s degree"
    out[raw[ms].notna()] = "Master’s degree"
    out[raw[ph].notna()] = "Post grad"
    return out.where(answered)


def education_2016(s):
    def level(x):
        if "PhD" in x or "Doctorate" in x or "Ph.D" in x:
            return "Post grad"
        if "Masters" in x:
            return "Master’s degree"
        if "B.S." in x or "Bachelors" in x:
            return "Bachelor’s degree"
        return "Less than a Bachelors"
    return s.dropna().apply(level).reindex(s.index)


# ---- one year / all years ----------------------------------------------------------------

def clean_year(raw, year):
    """Select, rename and filter one year's raw survey frame."""
    s = SCHEMA[year]
    df = pd.DataFrame({"Country": raw[s["country"]], "YearsCodePro": raw[s["exp"]]})
    if year <= 2016:
        df["Salary"] = raw[s["salary"]].apply(parse_salary_range)
    else:
        df["Salary"] = pd.to_numeric(raw[s["salary"]], errors="coerce")

    if s["edu"] is None:
        df["EdLevel"] = NOT_REPORTED
    elif year == 2015:
        df["EdLevel"] = education_2015(raw, s["edu"])
    elif year == 2016:
        df["EdLevel"] = education_2016(raw[s["edu"]])
    else:
        df["EdLevel"] = _drop_unanswered_education(raw[s["edu"]])

    keep = pd.Series(True, index=raw.index)
    if s["employment"]:
        keep &= raw[s["employment"]] == s["full_time"]
    if s["occupation"]:
        keep &= raw[s["occupation"]].fillna("") != "Student"

    df = df[keep].dropna().copy()
    df = df[(df["Salary"] >= MIN_SALARY) & (df["Salary"] <= MAX_SALARY)]
    df["Country"] = df["Country"].apply(clean_country)
    df = df.dropna(subset=["Country"])
    df["YearsCodePro"] = df["YearsCodePro"].apply(lambda v: clean_experience(v, year))
    df["EdLevel"] = df["EdLevel"].apply(lambda v: v if v == NOT_REPORTED else clean_education(v))
    df.insert(0, "Year", year)
    return df[["Year", "Country", "EdLevel", "YearsCodePro", "Salary"]]


def combine(frames, country_cutoff=COUNTRY_CUTOFF):
    """Concatenate cleaned yearly frames and drop rare countries."""
    df = pd.concat(frames, ignore_index=True)
    country_map = shorten_categories(df["Country"].value_counts(), country_cutoff)
    df["Country"] = df["Country"].map(country_map)
    return df[df["Country"] != "Other"].reset_index(drop=True)


def read_year(year, data_dir=DATA_DIR):
    s = SCHEMA[year]
    cols = [s["country"], s["exp"], s["salary"]]
    if isinstance(s["edu"], tuple):
        cols += list(s["edu"])
    elif s["edu"]:
        cols.append(s["edu"])
    cols += [c for c in (s["employment"], s["occupation"]) if c]
    path = data_path(year, data_dir)
    kw = dict(usecols=cols, low_memory=False, skiprows=s["skiprows"], header=s.get("header", 0))
    try:
        return pd.read_csv(path, **kw)
    except UnicodeDecodeError:  # the oldest files are not UTF-8
        return pd.read_csv(path, encoding="latin-1", **kw)


def load_survey(data_dir=DATA_DIR, years=None, country_cutoff=COUNTRY_CUTOFF):
    years = list(years) if years else available_years(data_dir)
    if not years:
        raise FileNotFoundError(f"No survey_results_<year>.csv files found in {data_dir}/ "
                                "(run `python download_data.py`)")
    return combine([clean_year(read_year(y, data_dir), y) for y in years], country_cutoff)
