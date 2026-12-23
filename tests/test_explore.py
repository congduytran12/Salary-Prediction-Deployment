"""Explore tables and page, on small synthetic surveys (the real survey is 1.5 GB and not in the repo)."""
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import build_explore_data  # noqa: E402
import explore_data  # noqa: E402
import explore_page  # noqa: E402
import salary_data  # noqa: E402
from test_salary import synthetic_raw, synthetic_survey  # noqa: E402


def survey(rows):
    """A cleaned-survey frame with just the columns the tables use."""
    return pd.DataFrame(rows, columns=["Year", "Country", "YearsCodePro", "Role", "Salary"])


# ---- tables ----------------------------------------------------------------------------

def test_counts_and_medians_are_per_group_and_per_year():
    df = survey([
        (2020, "India", 1, "Back-end", 10_000),
        (2020, "India", 2, "Back-end", 20_000),
        (2020, "India", 3, "Back-end", 90_000),   # an outlier moves the mean, not the median
        (2021, "India", 4, "Back-end", 30_000),
        (2021, "Germany", 4, "Data & ML", 70_000),
    ])
    country = explore_data.aggregate(df)["country"].set_index(["Scope", "Country"])
    assert country.loc[("2020", "India")].tolist() == [3, 20_000]
    assert country.loc[("2021", "India")].tolist() == [1, 30_000]
    assert country.loc[("All years", "India")].tolist() == [4, 25_000]
    assert country.loc[("All years", "Germany")].tolist() == [1, 70_000]


def test_year_table_has_one_row_per_survey_year():
    df = survey([(2020, "India", 1, "Back-end", 10_000), (2020, "India", 2, "Back-end", 30_000),
                 (2021, "India", 4, "Back-end", 50_000)])
    by_year = explore_data.aggregate(df)["year"]
    assert by_year.to_dict("list") == {"Year": [2020, 2021], "Respondents": [2, 1], "MedianSalary": [20_000, 50_000]}


def test_experience_is_banded_in_order_and_bands_do_not_overlap():
    years = [0.5, 1, 2.5, 3, 4.5, 5, 9.5, 10, 14, 15, 19, 20, 29.5, 30, 50]
    df = survey([(2020, "India", y, "Back-end", 10_000 * (i + 1)) for i, y in enumerate(years)])
    table = explore_data.aggregate(df)["experience"]
    pooled = table[table["Scope"] == explore_data.ALL_YEARS]
    assert pooled["Experience"].tolist() == explore_data.EXPERIENCE_LABELS
    assert pooled["Respondents"].tolist() == [1, 2, 2, 2, 2, 2, 2, 2]
    assert pooled["Respondents"].sum() == len(years)


def test_every_scope_is_present_in_every_table():
    df = synthetic_survey(cutoff=10)
    tables = explore_data.aggregate(df)
    scopes = {explore_data.ALL_YEARS, *map(str, sorted(df["Year"].unique()))}
    for name in ("country", "experience", "role"):
        assert set(tables[name]["Scope"]) == scopes
    assert tables["year"]["Year"].tolist() == sorted(df["Year"].unique())
    # the pooled counts add up to the sum of the yearly counts
    country = tables["country"]
    pooled = country[country["Scope"] == explore_data.ALL_YEARS].set_index("Country")["Respondents"]
    yearly = country[country["Scope"] != explore_data.ALL_YEARS].groupby("Country")["Respondents"].sum()
    assert pooled.sort_index().tolist() == yearly.sort_index().tolist()


def test_tables_survive_a_round_trip_through_csv(tmp_path):
    tables = explore_data.aggregate(synthetic_survey(cutoff=10))
    explore_data.write_tables(tables, tmp_path)
    back = explore_data.read_tables(tmp_path)
    assert set(back) == set(tables)
    for name in tables:
        pd.testing.assert_frame_equal(tables[name], back[name], check_dtype=False)


def test_missing_tables_read_as_none_and_wrong_columns_are_refused(tmp_path):
    assert explore_data.read_tables(tmp_path) is None
    explore_data.write_tables(explore_data.aggregate(synthetic_survey(years=[2020, 2021], cutoff=10)), tmp_path)
    pd.DataFrame({"Scope": ["2020"], "Country": ["India"], "Mean": [1]}).to_csv(tmp_path / "country.csv", index=False)
    with pytest.raises(ValueError, match="country.csv"):
        explore_data.read_tables(tmp_path)


def test_a_write_that_fails_halfway_leaves_the_previous_tables_in_place(tmp_path, monkeypatch):
    old = explore_data.aggregate(synthetic_survey(years=[2020, 2021], cutoff=10))
    new = explore_data.aggregate(synthetic_survey(years=[2020, 2021, 2022], cutoff=10))
    explore_data.write_tables(old, tmp_path)

    to_csv, calls = pd.DataFrame.to_csv, []

    def disk_full_on_the_third_table(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise OSError("No space left on device")
        return to_csv(self, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_csv", disk_full_on_the_third_table)
    with pytest.raises(OSError, match="No space"):
        explore_data.write_tables(new, tmp_path)

    back = explore_data.read_tables(tmp_path)  # still the old build, all four tables
    for name in old:
        pd.testing.assert_frame_equal(back[name], old[name], check_dtype=False)
    assert sorted(os.listdir(tmp_path)) == sorted(f"{name}.csv" for name in old)  # no half-written files left over


def test_tables_from_different_builds_are_refused(tmp_path):
    explore_data.write_tables(explore_data.aggregate(synthetic_survey(years=[2020, 2021], cutoff=10)), tmp_path)
    newer = explore_data.aggregate(synthetic_survey(years=[2020, 2021, 2022], cutoff=10))
    newer["country"].to_csv(tmp_path / "country.csv", index=False)  # only one of the four files was rebuilt
    with pytest.raises(ValueError, match="country.csv.*different builds"):
        explore_data.read_tables(tmp_path)


def test_build_script_writes_the_tables_from_survey_files(tmp_path):
    data_dir, table_dir = tmp_path / "data", tmp_path / "tables"
    data_dir.mkdir()
    for y in (2012, 2019, 2026):
        synthetic_raw(y).assign(Other=1).to_csv(salary_data.data_path(y, data_dir), index=False)
    build_explore_data.main(data_dir, table_dir, country_cutoff=10)
    tables = explore_data.read_tables(table_dir)
    assert tables["year"]["Year"].tolist() == [2012, 2019, 2026]

    # every table holds the counts and medians of the survey as the script loads it
    expected = explore_data.aggregate(salary_data.load_survey(data_dir, country_cutoff=10))
    for name, table in expected.items():
        pd.testing.assert_frame_equal(tables[name], table, check_dtype=False)
    # and for two years, the numbers of the cleaned respondents, worked out without the files or the script
    # (2012 is left out: its real file has a line that read_year skips, so the synthetic file loses its first row)
    per_year = tables["year"].set_index("Year")
    for y in (2019, 2026):
        cleaned = salary_data.clean_year(synthetic_raw(y), y)
        assert per_year.loc[y, "Respondents"] == len(cleaned)
        assert per_year.loc[y, "MedianSalary"] == round(cleaned["Salary"].median())


def test_build_script_refuses_to_write_empty_tables(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    synthetic_raw(2019).assign(Other=1).to_csv(salary_data.data_path(2019, data_dir), index=False)
    with pytest.raises(SystemExit, match="No respondents"):
        build_explore_data.main(data_dir, tmp_path / "tables", country_cutoff=10**9)
    assert not (tmp_path / "tables").exists()


def test_build_script_explains_what_to_do_without_survey_files(tmp_path):
    with pytest.raises(SystemExit) as stop:
        build_explore_data.main(tmp_path / "none", tmp_path / "tables")
    assert "download_data.py" in str(stop.value)


@pytest.mark.skipif(not os.path.isdir(ROOT / explore_data.TABLE_DIR), reason="tables not built yet")
def test_committed_tables_have_the_expected_columns():
    tables = explore_data.read_tables(ROOT / explore_data.TABLE_DIR)
    assert tables is not None
    for name, table in tables.items():
        assert len(table) > 0 and (table["MedianSalary"] > 0).all() and (table["Respondents"] > 0).all(), name


@pytest.mark.skipif(not os.path.isdir(ROOT / explore_data.TABLE_DIR), reason="tables not built yet")
def test_committed_tables_agree_with_each_other():
    """All four tables come from one survey frame: a folder that was only partly rebuilt would not add up."""
    tables = explore_data.read_tables(ROOT / explore_data.TABLE_DIR)
    per_year = tables["year"].set_index("Year")["Respondents"]
    for name in ("country", "experience", "role"):
        table = tables[name]
        pooled = table[table["Scope"] == explore_data.ALL_YEARS]
        assert pooled["Respondents"].sum() == per_year.sum(), name
        by_year = table[table["Scope"] != explore_data.ALL_YEARS].groupby("Scope")["Respondents"].sum()
        assert by_year.rename(index=int).to_dict() == per_year.to_dict(), name
    for name, table in tables.items():  # the survey cleaning keeps only salaries inside this range
        assert table["MedianSalary"].between(salary_data.MIN_SALARY, salary_data.MAX_SALARY).all(), name


# ---- page helpers ----------------------------------------------------------------------

def test_top_countries_plus_other_add_up_to_everyone():
    counts = pd.DataFrame({"Country": list("ABCDEFG"), "Respondents": [70, 50, 40, 30, 5, 3, 2]})
    shown = explore_page.top_n_with_other(counts, n=3)
    assert shown["Country"].tolist() == ["A", "B", "C", "Other (4 countries)"]
    assert shown["Respondents"].tolist() == [70, 50, 40, 40]
    assert shown["Share"].sum() == pytest.approx(1.0)
    assert shown["Share"].iloc[0] == pytest.approx(70 / 200)


def test_no_other_row_when_everything_fits():
    counts = pd.DataFrame({"Country": ["A", "B"], "Respondents": [3, 1]})
    assert explore_page.top_n_with_other(counts, n=5)["Country"].tolist() == ["A", "B"]


def test_small_groups_are_not_charted():
    table = pd.DataFrame({"Scope": ["2020"] * 3, "Country": ["A", "B", "C"],
                          "Respondents": [explore_data.MIN_RESPONDENTS, explore_data.MIN_RESPONDENTS - 1, 500],
                          "MedianSalary": [1, 2, 3]})
    assert explore_page.charted(table, "2020")["Country"].tolist() == ["A", "C"]


# ---- the page --------------------------------------------------------------------------

def run_explore(tmp_path, monkeypatch, tables=None):
    from streamlit.testing.v1 import AppTest

    monkeypatch.chdir(tmp_path)
    if tables is not None:
        explore_data.write_tables(tables, tmp_path / explore_data.TABLE_DIR)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    at.radio[0].set_value("Explore").run()
    return at


def charts(at):
    # Altair charts are "vega_lite_chart" elements; Streamlit versions before 1.5x called them "arrow_vega_lite_chart"
    return at.get("vega_lite_chart") or at.get("arrow_vega_lite_chart")


def chart_data(chart):
    """The rows a chart was given: Streamlit sends them to the browser as an Arrow table next to the chart spec."""
    import pyarrow as pa  # installed with Streamlit

    proto = chart.proto
    blob = proto.datasets[0].data.data if proto.datasets else proto.data.data  # older versions: one `data` table
    return pa.ipc.open_stream(blob).read_all().to_pandas()


def test_page_without_data_explains_how_to_build_it(tmp_path, monkeypatch):
    at = run_explore(tmp_path, monkeypatch)
    assert not at.exception
    assert len(at.error) == 1 and "build_explore_data.py" in at.error[0].value
    assert not charts(at)


def test_page_charts_the_tables_and_follows_the_year_filter(tmp_path, monkeypatch):
    df = synthetic_survey(cutoff=10)
    at = run_explore(tmp_path, monkeypatch, explore_data.aggregate(df))
    assert not at.exception and not at.error
    assert len(charts(at)) == 5  # countries (share), countries (median), experience, job type, survey year
    assert not at.get("imgs") and not at.get("pyplot")  # no more matplotlib pie
    assert at.selectbox[0].options[0] == "All years"

    def per_country(frame):  # the chart labels use the short country names
        return frame.groupby("Country").size().rename(index=explore_page.SHORT_NAMES).to_dict()

    in_2019 = df[df["Year"] == 2019]
    assert per_country(in_2019) != per_country(df)  # the year filter has something to change
    assert chart_data(charts(at)[0]).set_index("Country")["Respondents"].to_dict() == per_country(df)

    at.selectbox[0].set_value(2019).run()
    assert not at.exception
    assert len(charts(at)) == 4  # the survey-year trend only makes sense across all years
    share, median = (chart_data(chart).set_index("Country") for chart in charts(at)[:2])
    assert share["Respondents"].to_dict() == per_country(in_2019)
    medians = in_2019.groupby("Country")["Salary"].median().rename(index=explore_page.SHORT_NAMES)
    assert median["MedianSalary"].to_dict() == {country: round(value) for country, value in medians.items()}
    for chart in charts(at)[2:]:  # experience bands and job types: the same respondents of that one year
        assert chart_data(chart)["Respondents"].sum() == len(in_2019)


def test_page_reads_the_tables_again_after_they_were_rebuilt(tmp_path, monkeypatch):
    table_dir = tmp_path / explore_data.TABLE_DIR
    at = run_explore(tmp_path, monkeypatch, explore_data.aggregate(synthetic_survey(years=[2020, 2021], cutoff=10)))
    assert at.selectbox[0].options == ["All years", "2020", "2021"]

    rebuilt = explore_data.aggregate(synthetic_survey(years=[2020, 2021, 2022], cutoff=10))
    explore_data.write_tables(rebuilt, table_dir)  # the app keeps running while a new build lands
    at.run()
    assert not at.exception
    assert at.selectbox[0].options == ["All years", "2020", "2021", "2022"]


def test_page_falls_back_to_survey_files_when_there_are_no_tables(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    for y in range(2019, 2025):  # enough rows per country to pass the default country cutoff
        synthetic_raw(y).assign(Other=1).to_csv(salary_data.data_path(y, tmp_path / "data"), index=False)
    at = run_explore(tmp_path, monkeypatch)
    assert not at.exception and not at.error
    assert len(charts(at)) == 5
