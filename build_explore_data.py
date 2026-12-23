"""Write the tables behind the Explore page from the downloaded survey.

    python download_data.py          # about 1.5 GB, once
    python build_explore_data.py     # writes explore_data/*.csv
"""
import sys

from explore_data import TABLE_DIR, aggregate, write_tables
from salary_data import COUNTRY_CUTOFF, DATA_DIR, available_years, load_survey


def main(data_dir=DATA_DIR, table_dir=TABLE_DIR, country_cutoff=COUNTRY_CUTOFF):
    years = available_years(data_dir)
    if not years:
        sys.exit(f"No survey files in {data_dir}/. Run `python download_data.py` first.")
    df = load_survey(data_dir, country_cutoff=country_cutoff)
    if df.empty:
        sys.exit("No respondents are left after cleaning the survey files (see salary_data.py).")
    paths = write_tables(aggregate(df), table_dir)
    print(f"{len(df):,} respondents from {len(years)} survey years -> {', '.join(paths)}")


if __name__ == "__main__":
    main()
