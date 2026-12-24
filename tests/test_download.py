"""download_data.fetch, against small servers on this machine (the real survey files are 1.5 GB)."""
import http.client
import http.server
import os
import sys
import threading
import time
import urllib.error
from contextlib import contextmanager
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import download_data  # noqa: E402

BODY = b"Respondent,ConvertedComp\n" * 400


class Serves(http.server.BaseHTTPRequestHandler):
    """The whole file."""

    def headers_for_the_whole_file(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(BODY)))
        self.end_headers()

    def do_GET(self):
        self.headers_for_the_whole_file()
        self.wfile.write(BODY)

    def log_message(self, *args):
        pass


class Stalls(Serves):
    """Sends the headers and then goes quiet."""

    def do_GET(self):
        self.headers_for_the_whole_file()
        time.sleep(5)


class HangsUpEarly(Serves):
    """Promises the whole file, sends a part of it and closes the connection."""

    def do_GET(self):
        self.headers_for_the_whole_file()
        self.wfile.write(BODY[:100])


@contextmanager
def serve(handler):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True  # a handler that is still asleep must not hold up the end of the test
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/results.csv"
    finally:
        server.shutdown()
        server.server_close()


def test_a_download_lands_under_its_final_name_when_it_is_complete(tmp_path):
    dest = str(tmp_path / "survey_results_2019.csv")
    with serve(Serves) as url:
        download_data.fetch(url, dest)
    assert Path(dest).read_bytes() == BODY
    assert os.listdir(tmp_path) == ["survey_results_2019.csv"]  # no .part file left behind


def test_a_stalled_server_fails_instead_of_hanging(tmp_path):
    dest = str(tmp_path / "survey_results_2019.csv")
    started = time.monotonic()
    with serve(Stalls) as url, pytest.raises((TimeoutError, urllib.error.URLError)):
        download_data.fetch(url, dest, timeout=0.5)
    assert time.monotonic() - started < 4  # the server would have stayed quiet for 5 seconds
    assert os.listdir(tmp_path) == []


def test_a_download_that_stops_early_is_not_kept(tmp_path):
    """main() skips a file that exists, so a short one under the final name would never be fetched again."""
    dest = str(tmp_path / "survey_results_2019.csv")
    with serve(HangsUpEarly) as url, pytest.raises((OSError, http.client.IncompleteRead)):
        download_data.fetch(url, dest)
    assert os.listdir(tmp_path) == []
