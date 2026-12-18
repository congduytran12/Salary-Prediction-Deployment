import matplotlib.pyplot as plt
import streamlit as st

from salary_data import DATA_DIR, available_years, load_survey


@st.cache_data
def load_data():
    return load_survey()


def show_explore_page():
    st.title("Explore Software Engineer Salaries")

    if not available_years():
        st.error(f"No survey files in `{DATA_DIR}/`. Run `python download_data.py` (see README).")
        return
    df = load_data()
    years = sorted(df["Year"].unique())
    year = st.sidebar.selectbox("Survey year", ["All years"] + [int(y) for y in years], index=0)
    if year != "All years":
        df = df[df["Year"] == year]

    st.write(
        """
    ### Stack Overflow Developer Survey 2011-2026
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

    st.write("#### Median Salary by Job Type")
    st.bar_chart(df.groupby("Role")["Salary"].median().sort_values())

    if year == "All years":
        st.write("#### Median Salary by Survey Year")
        st.line_chart(df.groupby("Year")["Salary"].median())

