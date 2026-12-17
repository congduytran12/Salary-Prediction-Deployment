import os

import matplotlib.pyplot as plt
import streamlit as st

from salary_data import DATA_PATH, load_survey


@st.cache_data
def load_data():
    return load_survey()


def show_explore_page():
    st.title("Explore Software Engineer Salaries")

    if not os.path.exists(DATA_PATH):
        st.error(f"`{DATA_PATH}` not found. Download the Stack Overflow 2023 survey data (see README).")
        return
    df = load_data()

    st.write(
        """
    ### Stack Overflow Developer Survey 2023
    """
    )

    data = df["Country"].value_counts()

    fig1, ax1 = plt.subplots()
    ax1.pie(data, labels=data.index, autopct="%1.1f%%", shadow=True, startangle=90)
    ax1.axis("equal")  # Equal aspect ratio ensures that pie is drawn as a circle.

    st.write("""#### Number of Data from different countries""")

    st.pyplot(fig1)
    
    st.write(
        """
    #### Mean Salary Based On Country
    """
    )

    data = df.groupby(["Country"])["Salary"].mean().sort_values(ascending=True)
    st.bar_chart(data)

    st.write(
        """
    #### Mean Salary Based On Experience
    """
    )

    data = df.groupby("YearsCodePro")["Salary"].mean().sort_index()
    st.line_chart(data)

