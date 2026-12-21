"""Train and evaluate salary models on a held-out test set, then save the best one.

Usage:  python download_data.py && python train_model.py

Pools the Stack Overflow surveys of 2011-2026 (Year is a feature, so the model can follow
salary trends; Role and main programming languages are features too). Reports a random 80/20 hold-out and, separately, a forward-looking check:
train on earlier years, test on the latest year. Gradient boosting is trained with fixed settings (early stopping on a validation part of the training rows).
The app deploys the better of the decision tree and gradient boosting by cross-validated RMSE, never by test score.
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
from salary_model import BoostedModel, IntervalTree, boosting_pipeline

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
    boost = boosting_pipeline()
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
    return results, fitted, deployed, (len(X_tr), len(X_te)), interval


DEPLOYABLE = ("Decision Tree", "Gradient Boosting")


def deploy(name, estimator, X, y):
    """The model the app uses: the fitted estimator plus its salary range, built from the rows X, y."""
    if name == "Gradient Boosting":
        return BoostedModel(estimator).fit_intervals(X, y)
    return IntervalTree(estimator).fit_intervals(X, y)


def interval_scores(model, X, y):
    """How often the real salary falls inside the model's 10th-90th percentile range (target: 80%)."""
    low, high = model.predict_interval(X)
    y = np.asarray(y)
    return {"coverage": float(np.mean((y >= low) & (y <= high))), "mean_width": float(np.mean(high - low))}


def temporal_check(df, results, fitted, deployed="Decision Tree"):
    """Fit each model's chosen hyper-parameters on earlier years, test on the latest year."""
    last = df["Year"].max()
    tr, te = df[df["Year"] < last], df[df["Year"] == last]
    out = {"test_year": int(last), "n_train": len(tr), "n_test": len(te), "models": {}}
    for name, est in fitted.items():
        model = clone(est).fit(tr[FEATURES], tr["Salary"])
        out["models"][name] = scores(te["Salary"], model.predict(te[FEATURES]))
    model = deploy(deployed, clone(fitted[deployed]).fit(tr[FEATURES], tr["Salary"]), tr[FEATURES], tr["Salary"])
    out["interval"] = interval_scores(model, te[FEATURES], te["Salary"])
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

    print(f"\nSalary range (10th-90th percentile of the leaf, nominal 80%): the real salary is inside it for "
          f"{interval['coverage']:.1%} of the test rows, mean width ${interval['mean_width']:,.0f}")

    temporal = temporal_check(df, results, fitted, best)
    print(f"\nForward check: train on years < {temporal['test_year']} "
          f"({temporal['n_train']} rows), test on {temporal['test_year']} ({temporal['n_test']} rows)")
    for name, r in temporal["models"].items():
        print(f"{name:26s} RMSE {r['rmse']:9,.0f}  MAE {r['mae']:8,.0f}  R2 {r['r2']:6.3f}")
    print(f"Salary range on {temporal['test_year']}: inside the range for {temporal['interval']['coverage']:.1%}, "
          f"mean width ${temporal['interval']['mean_width']:,.0f}")

    # Refit the deployed model on all data; its salary range comes from the same data.
    final = deploy(best, clone(fitted[best]).fit(df[FEATURES], df["Salary"]), df[FEATURES], df["Salary"])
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
