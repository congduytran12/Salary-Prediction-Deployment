import gzip
import os
import pickle

import pandas as pd
import streamlit as st

from salary_data import EDUCATION_LEVELS

MODEL_PATH = "saved_steps.pkl.gz"


@st.cache_resource
def load_model(path=MODEL_PATH):
    with gzip.open(path, "rb") as file:
        return pickle.load(file)


def predict_salary(model, country, education, years, year):
    X = pd.DataFrame([{"Year": year, "Country": country, "EdLevel": education,
                       "YearsCodePro": float(years)}])
    return float(model.predict(X)[0])


def show_predict_page():
    st.title("Software Developer Salary Prediction")

    if not os.path.exists(MODEL_PATH):
        st.error(
            f"`{MODEL_PATH}` not found. Run `python download_data.py` and then "
            "`python train_model.py` first (see README)."
        )
        return

    data = load_model()
    st.write("### We need some information to predict the salary")

    country = st.selectbox("Country", data["countries"])
    education = st.selectbox("Education Level", EDUCATION_LEVELS)
    experience = st.slider("Years of Experience", 0, 50, 3)

    if st.button("Calculate Salary"):
        salary = predict_salary(data["model"], country, education, experience, data["year"])
        st.subheader(f"The estimated salary is ${salary:,.0f} per year")
        m = data.get("metrics")
        if m:
            st.caption(
                f"Model: {data.get('model_name', 'n/a')}. Typical error on unseen data: "
                f"about ±${m['rmse']:,.0f} (RMSE), ${m['mae']:,.0f} (MAE). "
                f"Based on the Stack Overflow surveys {data['years'][0]}-{data['years'][-1]} "
                f"(estimate for {data['year']}); treat it as a rough estimate."
            )
