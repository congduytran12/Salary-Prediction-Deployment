import os

import altair as alt
import pandas as pd
import streamlit as st

from explore_data import ALL_YEARS, EXPERIENCE_LABELS, MIN_RESPONDENTS, TABLE_DIR, aggregate, read_tables
from salary_data import COUNTRY_CUTOFF, DATA_DIR, available_years, load_survey

TOP_COUNTRIES = 10
LABELS = alt.Axis(labelLimit=240)  # the longest chart labels are country names
PADDING = {"left": 5, "top": 5, "right": 30, "bottom": 5}  # room for the last axis label and the bar labels
# shorter names for the chart labels only (the data keeps the names the survey uses)
SHORT_NAMES = {
    "United States of America": "United States",
    "United Kingdom of Great Britain and Northern Ireland": "United Kingdom",
    "Iran, Islamic Republic of...": "Iran",
    "Venezuela, Bolivarian Republic of...": "Venezuela",
    "Hong Kong (S.A.R.)": "Hong Kong",
    "Republic of North Macedonia": "North Macedonia",
    "United Republic of Tanzania": "Tanzania",
    "Syrian Arab Republic": "Syria",
    "Lao People's Democratic Republic": "Laos",
    "Libyan Arab Jamahiriya": "Libya",
}
SALARY_AXIS = alt.Axis(format="$,.0f")
SALARY_TOOLTIPS = [
    alt.Tooltip("MedianSalary:Q", title="Median salary", format="$,.0f"),
    alt.Tooltip("Respondents:Q", title="Respondents", format=","),
]


def folder_signature(folder):
    """Name, size and modified time of every file in a folder: it changes whenever a table or survey file is rebuilt."""
    stamps = []
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        try:
            stat = os.stat(os.path.join(folder, name))
        except FileNotFoundError:  # a temporary file that was removed while we looked
            continue
        stamps.append((name, stat.st_size, stat.st_mtime_ns))
    return tuple(stamps)


@st.cache_data
def load_tables(table_dir, data_dir, signature):
    """The precomputed tables; without them, aggregate local survey files; otherwise None.

    `signature` is not used in the body: being an argument, it is part of the cache key, so tables that were rebuilt
    while the app is running are read again instead of served from the cache (a key of the two paths alone never changes).
    """
    tables = read_tables(table_dir)
    if tables is None and available_years(data_dir):
        tables = aggregate(load_survey(data_dir))
    return tables


def top_n_with_other(counts, n=TOP_COUNTRIES):
    """The n biggest countries by Respondents, plus one row that adds up all the others."""
    counts = counts.sort_values("Respondents", ascending=False)
    top, rest = counts.head(n), counts.iloc[n:]
    if len(rest):
        other = pd.DataFrame({"Country": [f"Other ({len(rest)} countries)"], "Respondents": [rest["Respondents"].sum()]})
        top = pd.concat([top[["Country", "Respondents"]], other], ignore_index=True)
    return top[["Country", "Respondents"]].assign(Share=lambda d: d["Respondents"] / counts["Respondents"].sum())


def charted(table, scope):
    """Rows of one scope (a year or ALL_YEARS) with enough respondents for a meaningful median."""
    rows = table[(table["Scope"] == scope) & (table["Respondents"] >= MIN_RESPONDENTS)]
    return rows.drop(columns="Scope")


def short_names(rows):
    return rows.assign(Country=rows["Country"].map(lambda name: SHORT_NAMES.get(name, name))) if "Country" in rows else rows


def share_chart(counts):
    bars = alt.Chart(counts).encode(
        y=alt.Y("Country:N", sort=counts["Country"].tolist(), title=None, axis=LABELS),  # "Other" stays last
        x=alt.X("Respondents:Q", title="Respondents", scale=alt.Scale(domain=[0, counts["Respondents"].max() * 1.2])),
        tooltip=[alt.Tooltip("Respondents:Q", format=","), alt.Tooltip("Share:Q", format=".1%")],
    )
    labels = bars.mark_text(align="left", dx=4).encode(text=alt.Text("Share:Q", format=".1%"))
    return (bars.mark_bar() + labels).properties(width="container", height=alt.Step(24), padding=PADDING)


def median_bars(rows, category):
    """Horizontal bars, highest median first (the labels are long, so they run down the side)."""
    return (
        alt.Chart(rows)
        .mark_bar()
        .encode(
            y=alt.Y(f"{category}:N", sort="-x", title=None, axis=LABELS),
            x=alt.X("MedianSalary:Q", title="Median salary (USD per year)", axis=SALARY_AXIS),
            tooltip=[alt.Tooltip(f"{category}:N"), *SALARY_TOOLTIPS],
        )
        .properties(width="container", height=alt.Step(22), padding=PADDING)
    )


def median_line(rows, category, title, order="ascending", angle=0):
    return (
        alt.Chart(rows)
        .mark_line(point=True)
        .encode(
            x=alt.X(f"{category}:O", sort=order, title=title, axis=alt.Axis(labelAngle=angle, labelOverlap=angle == 0)),
            y=alt.Y("MedianSalary:Q", title="Median salary (USD per year)", axis=SALARY_AXIS, scale=alt.Scale(zero=True)),
            tooltip=[alt.Tooltip(f"{category}:O"), *SALARY_TOOLTIPS],
        )
        .properties(width="container", height=300, padding=PADDING)
    )


def show_chart(rows, make_chart, *args, **kwargs):
    if rows.empty:
        st.info(f"Fewer than {MIN_RESPONDENTS} respondents in every group, so there is nothing to chart here.")
    else:
        st.altair_chart(make_chart(rows, *args, **kwargs))


def show_explore_page():
    st.title("Explore Software Engineer Salaries")

    table_dir, data_dir = os.path.abspath(TABLE_DIR), os.path.abspath(DATA_DIR)
    tables = load_tables(table_dir, data_dir, (folder_signature(table_dir), folder_signature(data_dir)))
    if tables is None:
        st.error(
            f"The data for this page has not been built yet (no `{TABLE_DIR}/` folder and no survey files in "
            f"`{DATA_DIR}/`). Run `python download_data.py` and then `python build_explore_data.py` (see README)."
        )
        return

    years = sorted(int(y) for y in tables["year"]["Year"])
    choice = st.selectbox("Survey year", [ALL_YEARS, *years], index=0)  # in the page: a sidebar is hidden on phones
    scope = ALL_YEARS if choice == ALL_YEARS else str(choice)

    st.write(f"### Stack Overflow Developer Survey {years[0]}-{years[-1]}")
    st.caption(
        "Medians of salary in USD per year, for respondents employed full-time (2011-2014: all non-students, as "
        f"those surveys did not ask). Groups with fewer than {MIN_RESPONDENTS} respondents are left out of the salary "
        f"charts, and countries with fewer than {COUNTRY_CUTOFF:,} respondents over all years are not in the data. "
        "Salaries from 2011-2016 are midpoints of answer ranges, so they are less precise."
    )

    countries = tables["country"]
    st.write(f"#### Respondents by country (top {TOP_COUNTRIES}, the rest as \"Other\")")
    counts = countries[countries["Scope"] == scope]
    if counts.empty:
        st.info("No respondents for this year.")
    else:
        st.altair_chart(share_chart(short_names(top_n_with_other(counts))))

    st.write("#### Median salary by country")
    show_chart(short_names(charted(countries, scope)), median_bars, "Country")

    st.write("#### Median salary by years of professional experience")
    show_chart(charted(tables["experience"], scope), median_line, "Experience", "Years of professional experience",
               EXPERIENCE_LABELS, angle=-45)  # slanted, so that all eight bands keep their label on a phone

    st.write("#### Median salary by job type")
    show_chart(charted(tables["role"], scope), median_bars, "Role")

    if scope == ALL_YEARS:
        st.write("#### Median salary by survey year")
        by_year = tables["year"]
        show_chart(by_year[by_year["Respondents"] >= MIN_RESPONDENTS], median_line, "Year", "Survey year")
