import streamlit as st
from predict_page import show_predict_page
from explore_page import show_explore_page

st.set_page_config(page_title="Developer Salary Prediction", page_icon="💰", layout="centered")

page = st.radio("Page", ("Predict", "Explore"), horizontal=True, label_visibility="collapsed")

if page == "Predict":
    show_predict_page()
else:
    show_explore_page()
