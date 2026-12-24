"""tools/compare_variants.py: the numbers it reports, on small examples whose answers are known."""
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import salary_data  # noqa: E402
import salary_model  # noqa: E402
from test_salary import synthetic_survey  # noqa: E402
from tools import compare_variants as cv  # noqa: E402


def test_variant_names_and_targets():
    assert [cv.name_of(*v) for v in cv.VARIANTS] == ["dollars", "dollars+monotone", "log", "log+monotone"]
    y = np.array([1000.0, 50_000.0])
    assert np.allclose(cv.from_target(cv.to_target(y, True), True), y)
    assert np.array_equal(cv.to_target(y, False), y)


def test_pinball_loss_weights_the_two_sides_by_the_quantile():
    # y = 10, forecast 4: under-forecast by 6 costs tau * 6; y = 10, forecast 16: over-forecast by 6 costs (1 - tau) * 6
    assert cv.pinball([10.0], 4.0, 0.9) == pytest.approx(5.4)
    assert cv.pinball([10.0], 16.0, 0.9) == pytest.approx(0.6)
    assert cv.pinball([10.0, 10.0], np.array([4.0, 16.0]), 0.5) == pytest.approx(3.0)


def test_interval_metrics_count_coverage_width_and_the_penalty_for_missing():
    y = np.array([50_000.0, 50_000.0, 50_000.0, 50_000.0])
    low = np.array([40_000.0, 52_000.0, 40_000.0, 30_000.0])
    high = np.array([60_000.0, 60_000.0, 48_000.0, 70_000.0])
    m = cv.interval_metrics(y, low, high, alpha=0.2)
    assert m["coverage"] == 0.5
    assert m["mean_width"] == pytest.approx((20_000 + 8_000 + 8_000 + 40_000) / 4)
    assert m["median_width"] == pytest.approx(14_000)
    # score = width + (2 / alpha) * distance outside = width + 10 * miss: misses of 2,000 below and 2,000 above
    assert m["interval_score"] == pytest.approx((20_000 + (8_000 + 20_000) + (8_000 + 20_000) + 40_000) / 4)


def test_interval_metrics_cut_the_range_to_the_salaries_the_data_can_contain():
    m = cv.interval_metrics([50_000.0], [-5.0e6], [9.0e9])
    assert m["mean_width"] == salary_data.MAX_SALARY - salary_data.MIN_SALARY
    assert m["coverage"] == 1.0


def test_point_metrics_are_rmse_mae_and_r2():
    y = np.array([10.0, 20.0, 30.0])
    m = cv.point_metrics(y, np.array([12.0, 18.0, 33.0]))
    assert m["rmse"] == pytest.approx(np.sqrt((4 + 4 + 9) / 3))
    assert m["mae"] == pytest.approx(7 / 3)
    assert m["r2"] == pytest.approx(1 - 17 / 200)
    assert cv.point_metrics(y, y)["r2"] == 1.0


class Fixed:
    """A 'model' whose prediction is a column of the input plus a constant."""

    def __init__(self, column, shift=0.0):
        self.column, self.shift = column, shift

    def predict(self, X):
        return X[self.column].to_numpy(float) + self.shift


def test_the_conformal_range_moves_the_percentile_range_by_the_offset_measured_on_calibration_rows():
    pair = [Fixed("a", -10.0), Fixed("a", +10.0)]  # range: a - 10 to a + 10
    # calibration salaries fall 5, 0, 0, 0 outside... except one that is 30 above the high end
    X_cal = pd.DataFrame({"a": [100.0, 100.0, 100.0, 100.0, 100.0]})
    y_cal = np.array([100.0, 105.0, 95.0, 110.0, 140.0])  # distances outside: -10, -5, -5, 0, 30 -> scores
    X_test = pd.DataFrame({"a": [200.0]})
    low, high, offset = cv.cqr_range(pair, X_cal, y_cal, X_test, log=False)
    scores = np.array([-10.0, -5.0, -5.0, 0.0, 30.0])
    assert offset == pytest.approx(salary_model.conformal_offset(scores))
    assert low[0] == pytest.approx(190.0 - offset) and high[0] == pytest.approx(210.0 + offset)


def test_a_log_scale_range_is_moved_on_the_log_scale_and_returned_in_dollars():
    pair = [Fixed("a", -0.1), Fixed("a", +0.1)]
    X_cal = pd.DataFrame({"a": np.full(20, np.log(50_000.0))})
    y_cal = np.full(20, 50_000.0)  # inside the range everywhere: the offset is negative (the range is narrowed)
    low, high, offset = cv.cqr_range(pair, X_cal, y_cal, pd.DataFrame({"a": [np.log(60_000.0)]}), log=True)
    assert offset < 0
    assert low[0] == pytest.approx(60_000.0 * np.exp(-0.1 - offset)) and high[0] == pytest.approx(60_000.0 * np.exp(0.1 + offset))


def test_a_negative_offset_larger_than_half_the_range_does_not_turn_the_range_round():
    pair = [Fixed("lo"), Fixed("hi")]
    X_cal = pd.DataFrame({"lo": np.full(30, 20_000.0), "hi": np.full(30, 220_000.0)})
    y_cal = np.full(30, 120_000.0)  # every calibration salary is 100,000 inside both ends: the offset is -100,000
    X_test = pd.DataFrame({"lo": [60_000.0, 10_000.0], "hi": [100_000.0, 230_000.0]})
    low, high, offset = cv.cqr_range(pair, X_cal, y_cal, X_test, log=False)
    assert offset == pytest.approx(-100_000.0)
    assert (low <= high).all()
    assert low[0] == pytest.approx(80_000.0) and high[0] == pytest.approx(80_000.0)  # the ends would be 160,000 and 0: both go to the middle
    assert low[1] == pytest.approx(110_000.0) and high[1] == pytest.approx(130_000.0)  # an ordinary range is only moved
    metrics = cv.interval_metrics(np.array([80_000.0, 120_000.0]), low, high)
    assert metrics["mean_width"] == pytest.approx(10_000.0) and metrics["coverage"] == 1.0  # no negative width, no missed row


def test_a_crossed_log_scale_range_is_put_in_the_middle_of_the_log_scale():
    pair = [Fixed("lo"), Fixed("hi")]
    X_cal = pd.DataFrame({"lo": np.full(30, np.log(10_000.0)), "hi": np.full(30, np.log(1_000_000.0))})
    y_cal = np.full(30, 100_000.0)  # the centre of the range on the log scale: ln(10) = 2.3 inside each end
    X_test = pd.DataFrame({"lo": [np.log(50_000.0)], "hi": [np.log(80_000.0)]})
    low, high, offset = cv.cqr_range(pair, X_cal, y_cal, X_test, log=True)
    assert offset == pytest.approx(-np.log(10.0))
    assert low[0] == pytest.approx(high[0]) and low[0] == pytest.approx(np.sqrt(50_000.0 * 80_000.0))


def test_the_results_file_is_replaced_in_one_step(tmp_path):
    path = tmp_path / "runs.json"
    cv.save_json(str(path), {"runs": [1]})
    assert json.loads(path.read_text()) == {"runs": [1]}
    cv.save_json(str(path), {"runs": [1, 2]})
    assert json.loads(path.read_text()) == {"runs": [1, 2]}

    class NotJson:  # json.dump writes part of the file and then fails on this
        pass

    with pytest.raises(TypeError):
        cv.save_json(str(path), {"runs": [3], "after": NotJson()})
    assert json.loads(path.read_text()) == {"runs": [1, 2]}  # the earlier file is untouched
    assert [p.name for p in tmp_path.iterdir()] == ["runs.json"]  # and no half-written temporary file is left


def test_main_writes_the_results_after_every_seed_through_save_json(tmp_path, monkeypatch):
    writes = []
    run = lambda seed: {"seed": seed, "mode": "random", "variant": "dollars", "estimate": {"rmse": 1.0, "mae": 1.0, "r2": 0.5},  # noqa: E731
                        "experience": {"any_drop": 0.0, "drop_over_1000": 0.0, "largest_drop": 0.0},
                        "ranges": {"cqr": {"coverage": 0.8, "mean_width": 1.0, "median_width": 1.0, "interval_score": 1.0}}}
    monkeypatch.setattr(cv, "load_survey", lambda data_dir: pd.DataFrame({"a": range(7)}))
    monkeypatch.setattr(cv, "run_seed", lambda df, seed, forward, only, max_iter, log: [run(seed)])
    real = cv.save_json
    monkeypatch.setattr(cv, "save_json", lambda path, payload: (writes.append(len(payload["runs"])), real(path, payload))[1])
    out = tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", ["compare_variants.py", "--seeds", "3", "--out", str(out)])
    cv.main()
    assert writes == [1, 2, 3]
    saved = json.loads(out.read_text())
    assert saved["rows"] == 7 and [r["seed"] for r in saved["runs"]] == [0, 1, 2]
    assert [p.name for p in tmp_path.iterdir()] == ["out.json"]


class Steps:
    """Estimate of a profile as a function of YearsCodePro: `steps` is the list of values for 0, 1, 2, ... years."""

    def __init__(self, steps):
        self.steps = np.asarray(steps, dtype=float)

    def predict(self, X):
        years = np.clip(X["YearsCodePro"].to_numpy(int), 0, len(self.steps) - 1)
        return self.steps[years]


def test_experience_curves_report_how_often_and_how_far_the_estimate_drops():
    X = pd.DataFrame({"YearsCodePro": np.zeros(6)})
    rising = cv.experience_curves(Steps(np.arange(41) * 100.0), X, log=False)
    assert rising == {"any_drop": 0.0, "drop_over_1000": 0.0, "largest_drop": 0.0}
    dip = np.arange(41) * 100.0
    dip[20:] -= 2_500.0  # one fall of 2,500 dollars between years 19 and 20 (net of the 100 that is gained)
    falling = cv.experience_curves(Steps(dip), X, log=False)
    assert falling["any_drop"] == 1.0 and falling["drop_over_1000"] == 1.0
    assert falling["largest_drop"] == pytest.approx(2_400.0)
    small = np.arange(41) * 100.0
    small[20:] -= 150.0  # a fall of 50 dollars: a drop, but not over 1,000
    tiny = cv.experience_curves(Steps(small), X, log=False)
    assert tiny["any_drop"] == 1.0 and tiny["drop_over_1000"] == 0.0 and tiny["largest_drop"] == pytest.approx(50.0)


def test_the_split_of_a_random_run_and_of_a_forward_run():
    df = synthetic_survey()
    (X_tr, y_tr), (X_te, y_te), calibrations = cv.split(df, seed=0, forward=False)
    assert len(X_te) == math.ceil(0.2 * len(df)) and len(X_tr) + len(X_te) == len(df)  # scikit-learn rounds up
    assert [c[0] for c in calibrations] == ["random"]
    (_, fit), (_, cal) = calibrations[0][1], calibrations[0][2]
    assert len(cal) == math.ceil(cv.CALIBRATION_SHARE * len(X_tr)) and len(fit) + len(cal) == len(X_tr)

    (X_tr, _), (X_te, _), calibrations = cv.split(df, seed=0, forward=True)
    last = df["Year"].max()
    assert (X_te["Year"] == last).all() and (X_tr["Year"] < last).all()
    assert [c[0] for c in calibrations] == ["random", "last-year"]
    (fit_X, _), (cal_X, _) = calibrations[1][1], calibrations[1][2]
    assert (cal_X["Year"] == X_tr["Year"].max()).all() and (fit_X["Year"] < X_tr["Year"].max()).all()


def test_two_seeds_of_every_variant_run_end_to_end_on_a_small_survey():
    df = synthetic_survey()
    runs = cv.run_seed(df, seed=0, forward=True, only=None, max_iter=5, log=lambda s: None)
    assert [r["variant"] for r in runs] == ["dollars", "dollars+monotone", "log", "log+monotone"]
    for r in runs:
        assert r["mode"] == "forward"
        assert set(r["ranges"]) >= {"raw", "cqr", "cqr (calibrated on the last training year)"}
        for m in r["ranges"].values():
            assert 0 <= m["coverage"] <= 1 and m["mean_width"] > 0
        assert ("estimate_smeared" in r) == r["variant"].startswith("log")
        if r["variant"].endswith("monotone"):
            assert r["experience"]["any_drop"] == 0.0
    assert "current" in runs[0]["ranges"] and all("current" not in r["ranges"] for r in runs[1:])


def test_the_summary_averages_the_seeds_and_can_be_printed_again_from_the_saved_file(tmp_path, capsys):
    def run(seed, rmse):
        return {"seed": seed, "mode": "random", "variant": "dollars", "estimate": {"rmse": rmse, "mae": 1.0, "r2": 0.5},
                "experience": {"any_drop": 1.0, "drop_over_1000": 0.0, "largest_drop": 10.0},
                "ranges": {"cqr": {"coverage": 0.8, "mean_width": 100.0, "median_width": 90.0, "interval_score": 200.0,
                                   "offset": 1.0, "n_calibration": 5}}}

    runs = [run(0, 10.0), run(1, 14.0)]
    summary = cv.summarize(runs)
    assert summary.loc[("dollars", "estimate"), ("rmse", "mean")] == pytest.approx(12.0)
    assert summary.loc[("dollars", "estimate"), ("rmse", "std")] == pytest.approx(np.std([10.0, 14.0], ddof=1))
    assert summary.loc[("dollars", "range: cqr"), ("coverage", "mean")] == pytest.approx(0.8)
    saved = tmp_path / "saved.json"
    saved.write_text(json.dumps({"mode": "random", "rows": 123, "runs": runs}))
    sys.argv, old = ["compare_variants.py", "--summary", str(saved)], sys.argv
    try:
        cv.main()
    finally:
        sys.argv = old
    out = capsys.readouterr().out
    assert "random split, 123 rows" in out and "Mean (std) over 2 seeds: [0, 1]" in out and "range: cqr" in out
