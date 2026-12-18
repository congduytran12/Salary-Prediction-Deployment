"""Download the Stack Overflow Developer Survey CSVs (2011-2026) into data/.

Source: https://github.com/StackExchange/Survey (ODbL licence). The files are stored with
Git LFS, so they are fetched from media.githubusercontent.com. About 1.5 GB in total.
"""
import os
import sys
import urllib.request

from salary_data import DATA_DIR, YEARS, data_path

BASE = "https://media.githubusercontent.com/media/StackExchange/Survey/main/packages/archive"
REMOTE = {y: f"{BASE}/{y}/{'survey_results_public.csv' if y == 2026 else 'results.csv'}" for y in YEARS}


def main(years=YEARS):
    os.makedirs(DATA_DIR, exist_ok=True)
    for y in years:
        dest = data_path(y)
        if os.path.exists(dest):
            print(f"{y}: already downloaded")
            continue
        print(f"{y}: downloading {REMOTE[y]}")
        urllib.request.urlretrieve(REMOTE[y], dest + ".part")
        os.replace(dest + ".part", dest)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or YEARS)
