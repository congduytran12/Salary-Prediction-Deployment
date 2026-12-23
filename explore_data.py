"""Small precomputed tables behind the Explore page.

The survey files are about 1.5 GB and are neither in the repo nor in the hosted app, so the Explore page
reads the tables that `python build_explore_data.py` writes to explore_data/ (a few hundred KB).

Every table has one row per group and survey year plus the pooled "All years" scope, with the number of
respondents and the median salary (USD per year). Medians are used everywhere: a few very high salaries
move a mean a lot, and the survey has plenty of them.
"""
import os

import numpy as np
import pandas as pd

TABLE_DIR = "explore_data"
ALL_YEARS = "All years"
MIN_RESPONDENTS = 30  # a group smaller than this is not charted: its median would mostly be noise

# years of professional experience (midpoints of answer ranges included) -> band
EXPERIENCE_EDGES = [0, 1, 3, 5, 10, 15, 20, 30, np.inf]
EXPERIENCE_LABELS = ["<1", "1-2", "3-4", "5-9", "10-14", "15-19", "20-29", "30+"]

# table name -> column that names the group
GROUP_COLUMNS = {"country": "Country", "experience": "Experience", "role": "Role", "year": "Year"}
COLUMNS = {
    name: (["Year"] if name == "year" else ["Scope", column]) + ["Respondents", "MedianSalary"]
    for name, column in GROUP_COLUMNS.items()
}


def table_path(name, table_dir=TABLE_DIR):
    return os.path.join(table_dir, f"{name}.csv")


def _summary(df, column):
    salary = df.groupby(column, observed=True)["Salary"]
    out = pd.DataFrame({"Respondents": salary.size(), "MedianSalary": salary.median().round().astype(int)})
    return out.reset_index()


def _per_scope(df, column):
    """One summary for all years pooled and one for each survey year."""
    parts = [_summary(df, column).assign(Scope=ALL_YEARS)]
    parts += [_summary(part, column).assign(Scope=str(year)) for year, part in df.groupby("Year")]
    out = pd.concat(parts, ignore_index=True)
    out[column] = out[column].astype(str)
    order = EXPERIENCE_LABELS if column == "Experience" else sorted(out[column].unique())
    out[column] = pd.Categorical(out[column], categories=order, ordered=True)
    out = out.sort_values(["Scope", column]).reset_index(drop=True)
    out[column] = out[column].astype(str)
    return out[["Scope", column, "Respondents", "MedianSalary"]]


def aggregate(df):
    """The Explore tables from the cleaned survey frame returned by salary_data.load_survey."""
    df = df.assign(Experience=pd.cut(df["YearsCodePro"], EXPERIENCE_EDGES, labels=EXPERIENCE_LABELS, right=False))
    tables = {name: _per_scope(df, column) for name, column in GROUP_COLUMNS.items() if name != "year"}
    tables["year"] = _summary(df, "Year").sort_values("Year").reset_index(drop=True)
    return tables


def write_tables(tables, table_dir=TABLE_DIR):
    """Write all four tables to table_dir, or none of them.

    Each table goes to a temporary file first and the files are moved into place only when all four were written,
    so a write that fails halfway (disk full, job cancelled) leaves the previous tables as they were.
    """
    os.makedirs(table_dir, exist_ok=True)
    final = {name: table_path(name, table_dir) for name in GROUP_COLUMNS}
    temporary = {name: path + ".tmp" for name, path in final.items()}
    try:
        for name, path in temporary.items():
            tables[name].to_csv(path, index=False)
        for name, path in temporary.items():
            os.replace(path, final[name])
    finally:
        for path in temporary.values():  # only what a failure left behind
            if os.path.exists(path):
                os.remove(path)
    return list(final.values())


def read_tables(table_dir=TABLE_DIR):
    """The tables written by write_tables, or None if the folder does not have them all."""
    paths = {name: table_path(name, table_dir) for name in GROUP_COLUMNS}
    if not all(os.path.exists(path) for path in paths.values()):
        return None
    tables = {}
    for name, path in paths.items():
        table = pd.read_csv(path, dtype={"Scope": str})
        if list(table.columns) != COLUMNS[name]:
            raise ValueError(f"{path} has columns {list(table.columns)}, expected {COLUMNS[name]}. "
                             "Run `python build_explore_data.py` again.")
        tables[name] = table
    check_same_build(tables)
    return tables


def check_same_build(tables):
    """Raise ValueError unless the four tables add up to the same survey, as they do when one build wrote them all.

    A folder in which only some files were rebuilt (or copied) would chart numbers that do not belong together.
    """
    per_year = tables["year"].set_index("Year")["Respondents"].to_dict()
    for name in ("country", "experience", "role"):
        table = tables[name]
        pooled = table.loc[table["Scope"] == ALL_YEARS, "Respondents"].sum()
        by_year = table[table["Scope"] != ALL_YEARS].groupby("Scope")["Respondents"].sum()
        if pooled != sum(per_year.values()) or by_year.rename(index=int).to_dict() != per_year:
            raise ValueError(f"{name}.csv does not add up to year.csv: the tables are from different builds. "
                             "Run `python build_explore_data.py` again.")
