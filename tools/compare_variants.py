"""Compare salary-model variants on the same splits, for several seeds.

Usage:  python tools/compare_variants.py                      # random 80/20 split, seeds 0-4
        python tools/compare_variants.py --forward            # train on the years before the latest, test on the latest
        python tools/compare_variants.py --seeds 2 --only dollars,log+monotone --out /tmp/try.json

Four variants of the gradient boosting models (the estimate and the 10th and 90th percentile boosters that give the
range): trained on dollars or on log dollars, each without or with a monotone constraint on YearsCodePro (more years
of experience never lower the estimate).

Three salary ranges, each meant to contain the real salary for 80% of the rows:
  current  the two percentile boosters trained on all training rows, used as they are (what the app did before)
  raw      the same boosters trained on 80% of the training rows (so "raw" and "cqr" see the same rows)
  cqr      conformalized quantile regression (Romano, Patterson and Candes 2019): the other 20% of the training rows
           measure how far the real salary falls outside the raw range, and the range is widened or narrowed by that
           amount. For a new row that is exchangeable with the training rows the range then contains the real salary
           with probability at least 80%. Between years that is not guaranteed, which is what --forward measures.

Every range is clipped to the salaries the data can contain (MIN_SALARY to MAX_SALARY). The interval score (Gneiting and
Raftery 2007) adds the width and ten times (2 / alpha) how far a salary falls outside the range, so a range gets no
credit for being narrow when it misses; lower is better.

Writes the runs to metrics_variants.json (or --out) and prints the mean and standard deviation over the seeds.
`--summary FILE` prints that table again from a file written earlier (nothing is trained and no data is needed).
"""
import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from salary_data import DATA_DIR, MAX_SALARY, MIN_SALARY, load_survey  # noqa: E402
from salary_model import (CONFORMAL_ALPHA, QUANTILE_PARAMS, QUANTILES, boosting_pipeline, conformal_offset,  # noqa: E402
                          settle_crossed)
from train_model import FEATURES  # noqa: E402

CALIBRATION_SHARE = 0.2   # of the training rows
CURVE_ROWS = 1000         # test rows whose estimate is followed over 0-40 years of experience
CURVE_YEARS = np.arange(41.0)
VARIANTS = [(log, mono) for log in (False, True) for mono in (False, True)]


def name_of(log, mono):
    return ("log" if log else "dollars") + ("+monotone" if mono else "")


def to_target(y, log):
    y = np.asarray(y, dtype=float)
    return np.log(y) if log else y


def from_target(z, log):
    return np.exp(z) if log else z


def pinball(y, q, tau):
    d = np.asarray(y, dtype=float) - q
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def interval_metrics(y, low, high, alpha=CONFORMAL_ALPHA):
    y = np.asarray(y, dtype=float)
    low, high = np.clip(low, MIN_SALARY, MAX_SALARY), np.clip(high, MIN_SALARY, MAX_SALARY)
    width = high - low
    score = width + (2 / alpha) * (np.maximum(low - y, 0) + np.maximum(y - high, 0))
    return {"coverage": float(np.mean((y >= low) & (y <= high))), "mean_width": float(width.mean()),
            "median_width": float(np.median(width)), "interval_score": float(score.mean())}


def point_metrics(y, pred):
    y = np.asarray(y, dtype=float)
    err = pred - y
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
            "r2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2))}


def fit_pair(X, y, log, mono, seed, max_iter):
    """The 10th and 90th percentile boosters."""
    params = {**QUANTILE_PARAMS, "random_state": seed, "max_iter": max_iter}
    return [boosting_pipeline(monotone=mono, loss="quantile", quantile=q, **params).fit(X, to_target(y, log))
            for q in QUANTILES]


def predict_pair(pair, X):
    a, b = (m.predict(X) for m in pair)
    return np.minimum(a, b), np.maximum(a, b)


def cqr_range(pair, X_cal, y_cal, X_test, log):
    """(low, high, offset): the percentile range of X_test, moved by the conformal offset measured on the calibration rows.

    A negative offset larger than half of a range's width would turn that range round (low above high); such a range
    is put in the middle instead, the same way the app's BoostedModel does."""
    low_c, high_c = predict_pair(pair, X_cal)
    z = to_target(y_cal, log)
    offset = conformal_offset(np.maximum(low_c - z, z - high_c))
    low, high = predict_pair(pair, X_test)
    low, high = settle_crossed(low - offset, high + offset)
    return from_target(low, log), from_target(high, log), offset


def save_json(path, payload):
    """Write the file in one step: a run that is stopped (or fails) while writing leaves the earlier file, never half of one.

    The data goes to a temporary file in the same folder, which then replaces `path`. Two runs that write the same
    path cannot corrupt it either, but the later one replaces the earlier one's runs: give each run its own --out."""
    folder = os.path.dirname(os.path.abspath(path))
    handle, temporary = tempfile.mkstemp(dir=folder, prefix=os.path.basename(path) + ".", suffix=".tmp")
    try:
        with os.fdopen(handle, "w") as f:
            json.dump(payload, f, indent=1)
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise


def experience_curves(model, X, log):
    """How the estimate of the first test rows moves with 0 to 40 years of experience (everything else unchanged):
    the share of rows where it ever drops, the share where it ever drops by more than $1,000 between two
    consecutive years, and the average of the largest one-year drop (USD)."""
    rows = X.iloc[:CURVE_ROWS]
    big = rows.loc[rows.index.repeat(len(CURVE_YEARS))].copy()
    big["YearsCodePro"] = np.tile(CURVE_YEARS, len(rows))
    curve = from_target(np.asarray(model.predict(big)), log).reshape(len(rows), len(CURVE_YEARS))
    step = np.diff(curve, axis=1)
    return {"any_drop": float(np.mean(np.any(step < -1e-6, axis=1))),
            "drop_over_1000": float(np.mean(np.any(step < -1000, axis=1))),
            "largest_drop": float(np.mean(np.maximum(-step, 0).max(axis=1)))}


def split(df, seed, forward):
    """(train rows, test rows, [(calibration name, fit rows, calibration rows)]) of the data frame."""
    X, y = df[FEATURES], df["Salary"]
    if forward:
        last = df["Year"].max()
        train, test = df["Year"] < last, df["Year"] == last
        X_tr, y_tr, X_te, y_te = X[train], y[train], X[test], y[test]
    else:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    X_fit, X_cal, y_fit, y_cal = train_test_split(X_tr, y_tr, test_size=CALIBRATION_SHARE, random_state=seed + 1000)
    calibrations = [("random", (X_fit, y_fit), (X_cal, y_cal))]
    if forward:  # calibrate on the most recent training year: it is the nearest to the year that is predicted
        recent = X_tr["Year"] == X_tr["Year"].max()
        calibrations.append(("last-year", (X_tr[~recent], y_tr[~recent]), (X_tr[recent], y_tr[recent])))
    return (X_tr, y_tr), (X_te, y_te), calibrations


def run_seed(df, seed, forward, only, max_iter, log=print):
    (X_tr, y_tr), (X_te, y_te), calibrations = split(df, seed, forward)
    runs = []
    chosen = [v for v in VARIANTS if only is None or name_of(*v) in only]
    for is_log, mono in chosen:
        started = time.time()
        point = boosting_pipeline(monotone=mono, random_state=seed).fit(X_tr, to_target(y_tr, is_log))
        z_te = point.predict(X_te)
        record = {"seed": seed, "mode": "forward" if forward else "random", "variant": name_of(is_log, mono),
                  "n_train": len(X_tr), "n_test": len(X_te), "pair_max_iter": max_iter,
                  "estimate": point_metrics(y_te, from_target(z_te, is_log)),
                  "experience": experience_curves(point, X_te, is_log), "ranges": {}}
        if is_log:  # exp() of a log-scale estimate is a median-like value; Duan's smearing factor gives the mean
            smear = float(np.mean(np.exp(to_target(y_tr, True) - point.predict(X_tr))))
            record["estimate_smeared"] = point_metrics(y_te, smear * np.exp(z_te))
            record["smearing_factor"] = smear
        for cal_name, (X_fit, y_fit), (X_cal, y_cal) in calibrations:
            pair = fit_pair(X_fit, y_fit, is_log, mono, seed, max_iter)
            low, high = predict_pair(pair, X_te)
            z_true = to_target(y_te, is_log)
            suffix = "" if cal_name == "random" else " (calibrated on the last training year)"
            if cal_name == "random":
                record["ranges"]["raw"] = interval_metrics(y_te, from_target(low, is_log), from_target(high, is_log))
                record["pinball"] = {"p10": pinball(z_true, low, QUANTILES[0]), "p90": pinball(z_true, high, QUANTILES[1]),
                                     "scale": "log dollars" if is_log else "dollars"}
            c_low, c_high, offset = cqr_range(pair, X_cal, y_cal, X_te, is_log)
            record["ranges"]["cqr" + suffix] = {**interval_metrics(y_te, c_low, c_high), "offset": offset,
                                                "n_calibration": len(X_cal)}
        if not is_log and not mono:  # the range the app showed before: boosters trained on every training row
            current = fit_pair(X_tr, y_tr, False, False, seed, max_iter)
            low, high = predict_pair(current, X_te)
            record["ranges"]["current"] = interval_metrics(y_te, low, high)
        runs.append(record)
        log("seed %d %-16s %4.0fs  RMSE %7.0f  MAE %7.0f  cqr coverage %.3f" % (
            seed, record["variant"], time.time() - started, record["estimate"]["rmse"], record["estimate"]["mae"],
            record["ranges"]["cqr"]["coverage"]))
    return runs


def summarize(runs):
    """Mean and standard deviation over the seeds of every number, per variant (and range)."""
    rows = []
    for r in runs:
        for field in ("estimate", "estimate_smeared"):
            if field in r:
                rows.append({"variant": r["variant"], "part": field, "seed": r["seed"], **r[field]})
        rows.append({"variant": r["variant"], "part": "experience", "seed": r["seed"], **r["experience"]})
        for name, m in r["ranges"].items():
            rows.append({"variant": r["variant"], "part": "range: " + name, "seed": r["seed"],
                         **{k: v for k, v in m.items() if k not in ("n_calibration",)}})
    table = pd.DataFrame(rows)
    value_columns = [c for c in table.columns if c not in ("variant", "part", "seed")]
    return table.groupby(["variant", "part"], sort=False)[value_columns].agg(["mean", "std"])


def print_summary(runs):
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.float_format", lambda v: "%.4g" % v)
    summary = summarize(runs)
    seeds = sorted({r["seed"] for r in runs})
    print("\nMean (std) over %d seeds: %s\n" % (len(seeds), seeds))
    for part, columns in (("estimate", ["rmse", "mae", "r2"]), ("estimate_smeared", ["rmse", "mae", "r2"]),
                          ("experience", ["any_drop", "drop_over_1000", "largest_drop"])):
        if part in summary.index.get_level_values("part"):
            print(part)
            print(summary.xs(part, level="part")[columns].to_string(), "\n")
    for part in sorted({p for _, p in summary.index if p.startswith("range: ")}):
        print(part)
        print(summary.xs(part, level="part")[["coverage", "mean_width", "median_width", "interval_score"]].to_string(), "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--forward", action="store_true", help="train on years before the latest, test on the latest year")
    ap.add_argument("--only", help="comma-separated variants, e.g. dollars,log+monotone (default: all four)")
    ap.add_argument("--pair-iters", type=int, default=QUANTILE_PARAMS["max_iter"],
                    help="most boosting rounds of the 10th and 90th percentile boosters")
    ap.add_argument("--out", default=None, help="file for the runs (default metrics_variants[_forward].json); "
                                                "replaced in one step after every seed, so use one file per run")
    ap.add_argument("--summary", metavar="FILE", help="print the table of a file written by an earlier run and stop")
    args = ap.parse_args()
    if args.summary:
        with open(args.summary) as f:
            saved = json.load(f)
        print("%s split, %d rows" % (saved["mode"], saved["rows"]))
        print_summary(saved["runs"])
        return
    only = set(args.only.split(",")) if args.only else None
    out = args.out or ("metrics_variants_forward.json" if args.forward else "metrics_variants.json")

    df = load_survey(args.data_dir)
    runs = []
    for seed in range(args.seeds):
        runs += run_seed(df, seed, args.forward, only, args.pair_iters, log=lambda s: print(s, flush=True))
        # after every seed, so a stopped run keeps what it has (and never a half-written file)
        save_json(out, {"mode": "forward" if args.forward else "random", "calibration_share": CALIBRATION_SHARE,
                        "alpha": CONFORMAL_ALPHA, "rows": len(df), "runs": runs})
    print_summary(runs)
    print("Saved", out)


if __name__ == "__main__":
    main()
