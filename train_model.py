"""Train and evaluate salary models on a held-out test set, then save the best one.

Usage:  python download_data.py && python train_model.py

Pools the Stack Overflow surveys of 2011-2026 (Year is a feature, so the model can follow
salary trends; Role and main programming languages are features too). Reports a random 80/20 hold-out and, separately, a forward-looking check:
train on earlier years, test on the latest year. Gradient boosting is trained with fixed settings (early stopping on a validation part of the training rows),
with the estimate forced to be non-decreasing in years of experience (all else equal).
The app deploys the better of the decision tree and gradient boosting by cross-validated RMSE, never by test score.
The boosted model's salary range is calibrated on rows kept out of fitting its percentile boosters, so that it holds
for 80% of such rows (see salary_model.py); coverage is reported overall and by experience, country and year.
Writes saved_steps.pkl.gz (used by the app)
and metrics.json (results table).
"""
import argparse
import gzip
import json
import pickle

import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

from salary_data import DATA_DIR, LANG_COLUMNS, load_survey
from salary_model import CONFORMAL_ALPHA, BoostedModel, IntervalTree, boosting_pipeline

SEED = 0
FEATURES = ["Year", "Country", "EdLevel", "Role", "YearsCodePro", *LANG_COLUMNS]


def make_pipeline(model):
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), ["Country", "EdLevel", "Role"])],
        remainder="passthrough",  # Year, YearsCodePro and the language flags stay numeric
    )
    return Pipeline([("prep", pre), ("model", model)])


def candidates():
    return {
        "Baseline (mean salary)": (DummyRegressor(strategy="mean"), {}),
        "Linear Regression": (LinearRegression(), {}),
        "Decision Tree": (
            DecisionTreeRegressor(random_state=SEED),
            {"model__max_depth": [None, 12, 20], "model__min_samples_leaf": [20, 30, 60, 100]},
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=SEED, n_jobs=-1),
            # large leaves keep the saved model small (about 3 MB for 270k rows) at little cost in accuracy
            {"model__n_estimators": [100], "model__max_depth": [None, 14],
             "model__min_samples_leaf": [150, 250, 400]},
        ),
    }


def scores(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train(df, test_size=0.2, cv=3):
    X, y = df[FEATURES], df["Salary"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=SEED)
    results, fitted = {}, {}
    for name, (model, grid) in candidates().items():
        pipe = make_pipeline(model)
        if grid:
            search = GridSearchCV(pipe, grid, cv=cv, scoring="neg_root_mean_squared_error")
            search.fit(X_tr, y_tr)
            est, cv_rmse = search.best_estimator_, -search.best_score_
            best_params = search.best_params_
        else:
            est = pipe.fit(X_tr, y_tr)
            cv_rmse, best_params = None, {}
        results[name] = {
            "train": scores(y_tr, est.predict(X_tr)),
            "test": scores(y_te, est.predict(X_te)),
            "cv_rmse": None if cv_rmse is None else float(cv_rmse),
            "best_params": {k: (None if v is None else v) for k, v in best_params.items()},
        }
        fitted[name] = est
    boost = boosting_pipeline(monotone=True)  # more years of experience never lower the estimate (all else equal)
    cv_rmse = -cross_val_score(boost, X_tr, y_tr, cv=cv, scoring="neg_root_mean_squared_error").mean()
    boost.fit(X_tr, y_tr)
    results["Gradient Boosting"] = {
        "train": scores(y_tr, boost.predict(X_tr)),
        "test": scores(y_te, boost.predict(X_te)),
        "cv_rmse": float(cv_rmse),
        "best_params": {"max_iter": int(boost.named_steps["model"].n_iter_)},
    }
    fitted["Gradient Boosting"] = boost
    # Pick by cross-validated RMSE where available, never by test score.
    # Only these two give a salary range (leaf percentiles, or percentile boosters; see salary_model.py).
    deployed = min(DEPLOYABLE, key=lambda k: results[k]["cv_rmse"])
    model = deploy(deployed, fitted[deployed], X_tr, y_tr)
    interval = interval_scores(model, X_te, y_te)
    interval["experience_check"] = experience_check(model, X_te)
    return results, fitted, deployed, (len(X_tr), len(X_te)), interval


DEPLOYABLE = ("Decision Tree", "Gradient Boosting")


def deploy(name, estimator, X, y):
    """The model the app uses: the fitted estimator plus its salary range, built from the rows X, y."""
    if name == "Gradient Boosting":
        return BoostedModel(estimator).fit_intervals(X, y)
    return IntervalTree(estimator).fit_intervals(X, y)


# (from, until, name): from <= years < until. The bands touch, so no value falls between them: the survey also holds
# fractional years (midpoints of answer ranges such as 2.5 or 5.5), which integer edges like "2" and "3" would drop.
EXPERIENCE_BUCKETS = [(0, 3, "0-2 years"), (3, 6, "3-5 years"), (6, 11, "6-10 years"), (11, 21, "11-20 years"),
                      (21, float("inf"), "21+ years")]
TOP_COUNTRIES = 8
MIN_GROUP = 30  # a group with fewer test rows than this is not reported (its coverage would be mostly noise)


def interval_scores(model, X, y, breakdown=True):
    """How the model's salary range does on rows X, y (target: it holds for 80%).

    coverage: share of real salaries inside the range; mean/median width in dollars; interval_score (Gneiting and
    Raftery: the width plus 2 / alpha times how far a salary lies outside, averaged; lower is better).
    breakdown: the same coverage for experience groups, the most frequent countries and each survey year: the
    range is calibrated for rows in general, so some groups are covered more and some less."""
    low, high = model.predict_interval(X)
    y = np.asarray(y, dtype=float)
    inside = (y >= low) & (y <= high)
    penalty = (2 / CONFORMAL_ALPHA) * (np.maximum(low - y, 0) + np.maximum(y - high, 0))
    out = {"coverage": float(inside.mean()), "mean_width": float(np.mean(high - low)),
           "median_width": float(np.median(high - low)), "interval_score": float(np.mean(high - low + penalty)),
           "n": int(len(y))}
    if getattr(model, "calibration_rows", 0):
        out["calibration_rows"], out["offset"] = int(model.calibration_rows), float(model.q_hat)
    if breakdown:
        def part(mask):
            mask = np.asarray(mask)
            return {"n": int(mask.sum()), "coverage": float(inside[mask].mean()), "mean_width": float(np.mean((high - low)[mask]))}

        bands = {name: (X["YearsCodePro"] >= a) & (X["YearsCodePro"] < b) for a, b, name in EXPERIENCE_BUCKETS}
        out["by_experience"] = {name: part(mask) for name, mask in bands.items() if mask.sum() >= MIN_GROUP}
        top = X["Country"].value_counts().head(TOP_COUNTRIES).index
        out["by_country"] = {c: part(X["Country"] == c) for c in top if (X["Country"] == c).sum() >= MIN_GROUP}
        out["by_year"] = {str(int(yr)): part(X["Year"] == yr) for yr in sorted(X["Year"].unique())
                          if (X["Year"] == yr).sum() >= MIN_GROUP}
    return out


def missing_guarantees(model):
    """What the README and the prediction page promise for the deployed gradient booster that this model does not give
    (an empty list for a calibrated, experience-constrained BoostedModel)."""
    missing = []
    if not getattr(model, "calibrated", False):
        missing.append("a salary range calibrated to hold for 80% of developers")
    if not getattr(model, "monotone_in_experience", False):
        missing.append("an estimate that never falls with more years of experience")
    return missing


def experience_check(model, X, rows=300, max_years=40, seed=0):
    """How far the estimate and the two ends of the range can fall as one profile gains a year of experience.

    The same `rows` test profiles are given 0, 1, ... max_years years of experience, everything else unchanged.
    Returns the largest fall (in dollars, 0 if there is none) of the estimate, the low end and the high end between
    two neighbouring years, over all those profiles."""
    sample = X.sample(n=min(rows, len(X)), random_state=seed).reset_index(drop=True)
    estimate, low, high = [], [], []
    for years in range(max_years + 1):
        profile = sample.assign(YearsCodePro=float(years))
        lo, hi = model.predict_interval(profile)
        estimate.append(np.asarray(model.predict(profile), dtype=float))
        low.append(lo)
        high.append(hi)

    def largest_fall(values):
        return float(max(0.0, -np.diff(np.array(values), axis=0).min()))

    return {"profiles": len(sample), "estimate_largest_fall": largest_fall(estimate),
            "low_largest_fall": largest_fall(low), "high_largest_fall": largest_fall(high)}


def temporal_check(df, results, fitted, deployed="Decision Tree"):
    """Fit each model's chosen hyper-parameters on earlier years, test on the latest year."""
    last = df["Year"].max()
    tr, te = df[df["Year"] < last], df[df["Year"] == last]
    out = {"test_year": int(last), "n_train": len(tr), "n_test": len(te), "models": {}}
    for name, est in fitted.items():
        model = clone(est).fit(tr[FEATURES], tr["Salary"])
        out["models"][name] = scores(te["Salary"], model.predict(te[FEATURES]))
    model = deploy(deployed, clone(fitted[deployed]).fit(tr[FEATURES], tr["Salary"]), tr[FEATURES], tr["Salary"])
    out["interval"] = interval_scores(model, te[FEATURES], te["Salary"], breakdown=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--out", default="saved_steps.pkl.gz")
    ap.add_argument("--metrics", default="metrics.json")
    args = ap.parse_args()

    df = load_survey(args.data_dir)
    results, fitted, best, (n_tr, n_te), interval = train(df)

    print(f"{len(df)} rows ({n_tr} train / {n_te} test), deployed (best by CV): {best}\n")
    print(f"{'Model':26s} {'train RMSE':>11s} {'test RMSE':>10s} {'test MAE':>9s} {'test R2':>8s}")
    for name, r in results.items():
        print(f"{name:26s} {r['train']['rmse']:11,.0f} {r['test']['rmse']:10,.0f} "
              f"{r['test']['mae']:9,.0f} {r['test']['r2']:8.3f}")

    print(f"\nSalary range (nominal 80%): the real salary is inside it for {interval['coverage']:.1%} of the "
          f"test rows, mean width ${interval['mean_width']:,.0f} (median ${interval['median_width']:,.0f}), "
          f"interval score {interval['interval_score']:,.0f}")
    check = interval["experience_check"]
    print(f"  more experience, same profile: the estimate falls by at most ${check['estimate_largest_fall']:,.0f}, "
          f"the low end by ${check['low_largest_fall']:,.0f}, the high end by ${check['high_largest_fall']:,.0f} "
          f"({check['profiles']} test profiles, 0 to 40 years)")
    for title, key in (("experience", "by_experience"), ("country", "by_country")):
        print(f"  by {title}: " + ", ".join(f"{k} {v['coverage']:.1%}" for k, v in interval.get(key, {}).items()))
    years = interval.get("by_year", {})
    if years:
        worst = min(years, key=lambda k: years[k]["coverage"])
        best_year = max(years, key=lambda k: years[k]["coverage"])
        print(f"  by year: from {years[worst]['coverage']:.1%} ({worst}) to {years[best_year]['coverage']:.1%} ({best_year})")

    temporal = temporal_check(df, results, fitted, best)
    print(f"\nForward check: train on years < {temporal['test_year']} "
          f"({temporal['n_train']} rows), test on {temporal['test_year']} ({temporal['n_test']} rows)")
    for name, r in temporal["models"].items():
        print(f"{name:26s} RMSE {r['rmse']:9,.0f}  MAE {r['mae']:8,.0f}  R2 {r['r2']:6.3f}")
    print(f"Salary range on {temporal['test_year']}: inside the range for {temporal['interval']['coverage']:.1%}, "
          f"mean width ${temporal['interval']['mean_width']:,.0f}")

    # Refit the deployed model on all data; its salary range comes from the same data.
    final = deploy(best, clone(fitted[best]).fit(df[FEATURES], df["Salary"]), df[FEATURES], df["Salary"])
    missing = missing_guarantees(final)
    if missing:
        print(f"\nNote: the deployed {best} model lacks {' and '.join(missing)}. The prediction page does not "
              "promise them for it (README, Prediction range).")
    payload = {
        "model": final,
        "model_name": best,
        "countries": sorted(df["Country"].unique()),
        "metrics": results[best]["test"],
        "interval": interval,
        "year": int(df["Year"].max()),   # the app predicts for the latest survey year
        "years": sorted(int(y) for y in df["Year"].unique()),
        "roles": sorted(df["Role"].unique()),
    }
    with gzip.open(args.out, "wb", compresslevel=9) as f:
        pickle.dump(payload, f)
    with open(args.metrics, "w") as f:
        json.dump({"n_rows": len(df), "n_train": n_tr, "n_test": n_te,
                   "selected": best, "deployed": best, "interval": interval,
                   "features": FEATURES, "years": sorted(int(y) for y in df["Year"].unique()),
                   "models": results, "forward_check": temporal}, f, indent=2)
    print(f"\nSaved {args.out} and {args.metrics}")


if __name__ == "__main__":
    main()
