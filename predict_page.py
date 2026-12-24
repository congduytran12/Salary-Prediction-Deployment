import gzip
import os
import pickle

import numpy as np
import pandas as pd
import streamlit as st

from salary_data import EDUCATION_LEVELS, LANG_COLUMNS, LANGUAGES, MAX_SALARY, MIN_SALARY, ROLES
import salary_model  # noqa: F401  (the pickled model uses its IntervalTree and BoostedModel classes)
from salary_explain import explain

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


def within_survey_salaries(values):
    """Cut estimates to the salaries the survey data can contain (the rows outside MIN_SALARY..MAX_SALARY are dropped)."""
    return np.clip(values, MIN_SALARY, MAX_SALARY)


def predict_salary(model, country, education, years, year, role="Full-stack", languages=()):
    return float(within_survey_salaries(model.predict(make_row(country, education, years, year, role, languages))[0]))


def predict_range(model, country, education, years, year, role="Full-stack", languages=()):
    """(estimate, low, high): the model's estimate and its salary range, all within MIN_SALARY..MAX_SALARY.

    The range is the one the model gives and training measures (salary_model.py), unchanged: it is not stretched to
    contain the estimate, because then the share of salaries inside it would no longer be the measured one. So the
    estimate can lie outside the range (the estimate is an average, the range follows percentiles); the page says so."""
    X = make_row(country, education, years, year, role, languages)
    low, high = model.predict_interval(X)
    estimate = float(within_survey_salaries(model.predict(X)[0]))
    return estimate, float(within_survey_salaries(low[0])), float(within_survey_salaries(high[0]))


def range_text(model, low, high, held=None):
    """The sentence under the salary range: what this model's range is built to do, and no more than that.

    The range of a calibrated gradient booster is built to hold for 80% of developers. The leaf percentiles of the
    decision tree, and a model saved before the range was calibrated, are not: the page does not promise 80% for them.
    held: the share of unseen survey rows inside the range, measured when the model was trained."""
    text = f"Salary range: **${low:,.0f}** to **${high:,.0f}**. "
    if getattr(model, "calibrated", False):
        text += ("It is built to contain the real salary of about 80% of developers overall; "
                 "for one particular profile the real share can be higher or lower.")
    else:
        text += ("It shows the 10th to 90th percentile of the salaries of similar developers in the survey. It is not "
                 "calibrated, so the share of real salaries inside it can be well below 80%.")
    if held:
        text += f" On survey rows the model had not seen, ranges like this held for {held:.0%} of them."
    return text


EXPERIENCE_CURVE = range(0, 31)


def experience_curve(model, country, education, year, role="Full-stack", languages=()):
    """The estimate for 0 to 30 years of experience, everything else as given (one pandas Series)."""
    rows = pd.concat([make_row(country, education, y, year, role, languages) for y in EXPERIENCE_CURVE],
                     ignore_index=True)
    return pd.Series(within_survey_salaries(model.predict(rows)), index=list(EXPERIENCE_CURVE),
                     name="Estimated salary (USD per year)")


def show_explanation(model, country, education, experience, year, role, languages):
    """The 'why' behind one estimate: what moved it from the average, and how it changes with experience."""
    base, rows = explain(model, make_row(country, education, experience, year, role, languages))
    with st.expander("Why this estimate?"):
        st.write(
            f"The model starts from the typical estimate for a survey answer (**${base:,.0f}**). Each answer below then "
            "moves the estimate up or down. Answers that change nothing are not listed."
        )
        if rows:
            table = pd.DataFrame({"Change (USD per year)": [round(change) for _, change in rows]},
                                 index=[name for name, _ in rows])
            st.bar_chart(table, horizontal=True)
            st.dataframe(table, use_container_width=True)
        st.write("**How the estimate changes with experience** (the other answers stay as chosen):")
        curve = experience_curve(model, country, education, year, role, languages)
        st.line_chart(curve, x_label="Years of professional experience", y_label="USD per year")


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
        held = (data.get("interval") or {}).get("coverage")
        st.write(range_text(data["model"], low, high, held))
        if not low <= salary <= high:
            st.caption("The estimate lies outside this range: the estimate is an average and the range follows the "
                       "10th and 90th percentile of salaries, and for a very uneven group of salaries the two can "
                       "disagree. Rely on the range.")
        show_explanation(data["model"], country, education, experience, data["year"], role, languages)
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
