"""Download the Stack Overflow Developer Survey CSVs (2011-2026) into data/.

Source: https://github.com/StackExchange/Survey (ODbL licence). The files are stored with
Git LFS, so they are fetched from media.githubusercontent.com. About 1.5 GB in total.
"""
import os
import shutil
import sys
import urllib.request

from salary_data import DATA_DIR, YEARS, data_path

BASE = "https://media.githubusercontent.com/media/StackExchange/Survey/main/packages/archive"
REMOTE = {y: f"{BASE}/{y}/{'survey_results_public.csv' if y == 2026 else 'results.csv'}" for y in YEARS}
TIMEOUT = 60  # seconds the server may stay silent before a download is given up (a whole download takes longer)


def fetch(url, dest, timeout=TIMEOUT):
    """Download url to dest. A stalled server raises after `timeout` seconds instead of hanging the job.

    The bytes go to dest + ".part" first and are checked against Content-Length, so a dropped connection never
    leaves a half-downloaded file under the final name (which main() would later treat as already downloaded).
    """
    part = dest + ".part"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response, open(part, "wb") as out:
            expected = response.headers.get("Content-Length")
            shutil.copyfileobj(response, out)
            received = out.tell()
        if expected is not None and received != int(expected):
            raise OSError(f"{url}: received {received:,} of {int(expected):,} bytes")
        os.replace(part, dest)
    finally:
        if os.path.exists(part):
            os.remove(part)


def main(years=YEARS):
    os.makedirs(DATA_DIR, exist_ok=True)
    for y in years:
        dest = data_path(y)
        if os.path.exists(dest):
            print(f"{y}: already downloaded")
            continue
        print(f"{y}: downloading {REMOTE[y]}")
        fetch(REMOTE[y], dest)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or YEARS)
