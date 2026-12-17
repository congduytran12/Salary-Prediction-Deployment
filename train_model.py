"""Train and evaluate salary models on a held-out test set, then save the best one.

Usage:  python train_model.py [--data data_2023/survey_results_public.csv]

Writes saved_steps.pkl (used by the app) and metrics.json (results table).
"""
import argparse
import json
import pickle

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

from salary_data import DATA_PATH, load_survey

SEED = 0
FEATURES = ["Country", "EdLevel", "YearsCodePro"]


def make_pipeline(model):
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), ["Country", "EdLevel"])],
        remainder="passthrough",  # YearsCodePro stays numeric
    )
    return Pipeline([("prep", pre), ("model", model)])


def candidates():
    return {
        "Baseline (mean salary)": (DummyRegressor(strategy="mean"), {}),
        "Linear Regression": (LinearRegression(), {}),
        "Decision Tree": (
            DecisionTreeRegressor(random_state=SEED),
            {"model__max_depth": [None, 3, 5, 8, 12], "model__min_samples_leaf": [1, 10, 30]},
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=SEED, n_jobs=-1),
            {"model__n_estimators": [100, 300], "model__max_depth": [None, 8, 12],
             "model__min_samples_leaf": [5, 20]},
        ),
    }


def scores(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train(df, test_size=0.2, cv=5):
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
    # Pick by cross-validated RMSE where available, never by test score.
    real = {k: v for k, v in results.items() if v["cv_rmse"] is not None}
    best_name = min(real, key=lambda k: real[k]["cv_rmse"])
    return results, fitted, best_name, (len(X_tr), len(X_te))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA_PATH)
    ap.add_argument("--out", default="saved_steps.pkl")
    ap.add_argument("--metrics", default="metrics.json")
    args = ap.parse_args()

    df = load_survey(args.data)
    results, fitted, best, (n_tr, n_te) = train(df)

    print(f"{len(df)} rows ({n_tr} train / {n_te} test), best by CV: {best}\n")
    print(f"{'Model':26s} {'train RMSE':>11s} {'test RMSE':>10s} {'test MAE':>9s} {'test R2':>8s}")
    for name, r in results.items():
        print(f"{name:26s} {r['train']['rmse']:11,.0f} {r['test']['rmse']:10,.0f} "
              f"{r['test']['mae']:9,.0f} {r['test']['r2']:8.3f}")

    # Refit the chosen model on all data for the deployed app.
    final = make_pipeline(type(fitted[best].named_steps["model"])(
        **fitted[best].named_steps["model"].get_params()))
    final.fit(df[FEATURES], df["Salary"])
    payload = {
        "model": final,
        "model_name": best,
        "countries": sorted(df["Country"].unique()),
        "metrics": results[best]["test"],
    }
    with open(args.out, "wb") as f:
        pickle.dump(payload, f)
    with open(args.metrics, "w") as f:
        json.dump({"n_rows": len(df), "n_train": n_tr, "n_test": n_te,
                   "selected": best, "models": results}, f, indent=2)
    print(f"\nSaved {args.out} and {args.metrics}")


if __name__ == "__main__":
    main()
