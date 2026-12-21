import gzip
import os
import pickle

import pandas as pd
import streamlit as st

from salary_data import EDUCATION_LEVELS, LANG_COLUMNS, LANGUAGES, ROLES
import salary_model  # noqa: F401  (the pickled model uses its IntervalTree class)

MODEL_PATH = "saved_steps.pkl.gz"


@st.cache_resource
def load_model(path=MODEL_PATH):
    with gzip.open(path, "rb") as file:
        return pickle.load(file)


def make_row(country, education, years, year, role="Full-stack", languages=()):
    row = {"Year": year, "Country": country, "EdLevel": education, "Role": role,
           "YearsCodePro": float(years)}
    row.update({col: int(lang in languages) for lang, col in zip(LANGUAGES, LANG_COLUMNS)})
    return pd.DataFrame([row])


def predict_salary(model, country, education, years, year, role="Full-stack", languages=()):
    return float(model.predict(make_row(country, education, years, year, role, languages))[0])


def predict_range(model, country, education, years, year, role="Full-stack", languages=()):
    """(estimate, low, high): the tree's estimate and the 10th-90th percentile of similar developers."""
    X = make_row(country, education, years, year, role, languages)
    low, high = model.predict_interval(X)
    estimate = float(model.predict(X)[0])
    return estimate, min(float(low[0]), estimate), max(float(high[0]), estimate)


def show_predict_page():
    st.title("Software Developer Salary Prediction")

    if not os.path.exists(MODEL_PATH):
        st.error(
            f"`{MODEL_PATH}` not found. Run `python download_data.py` and then "
            "`python train_model.py` first (see README)."
        )
        return

    data = load_model()
    st.write("### Describe the developer")

    countries = data["countries"]
    default_country = countries.index("United States of America") if "United States of America" in countries else 0
    left, right = st.columns(2)
    country = left.selectbox("Country", countries, index=default_country)
    education = right.selectbox("Education Level", EDUCATION_LEVELS)
    role = left.selectbox("Job type", ROLES, index=ROLES.index("Full-stack"))
    experience = right.slider("Years of professional experience", 0, 50, 3)
    languages = st.multiselect("Languages you work with", LANGUAGES, default=["Python"])

    if st.button("Calculate salary", type="primary"):
        salary, low, high = predict_range(data["model"], country, education, experience,
                                          data["year"], role, languages)
        st.metric("Estimated salary per year", f"${salary:,.0f}")
        st.write(f"Most developers like this earn between **${low:,.0f}** and **${high:,.0f}** "
                 "(10th to 90th percentile of similar survey answers).")
        m = data.get("metrics")
        if m:
            if m["rmse"] >= 0.8 * salary:
                st.warning(
                    f"The model's typical error (±${m['rmse']:,.0f}) is about as large as this estimate, "
                    "so use the range above rather than the single number."
                )
            st.caption(
                f"Model: {data.get('model_name', 'n/a')}. Typical error on unseen data: "
                f"about ±${m['rmse']:,.0f} (RMSE), ${m['mae']:,.0f} (MAE). "
                f"Based on the Stack Overflow surveys {data['years'][0]}-{data['years'][-1]} "
                f"(estimate for {data['year']}); treat it as a rough estimate."
            )
