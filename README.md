# Build A Salary Prediction Web App With Streamlit

Build a Machine Learning web application from scratch in Python with Streamlit. We use real world data to build a machine learning model. Firstly, we analyze the data and build our model, then we build the web app using streamlit.

## Stackoverflow Survey Data:
* https://survey.stackoverflow.co/2023  
* https://insights.stackoverflow.com/survey

## Prediction Example
![plot](./images/predict.png)

## Number of Data from Different Countries
![plot](./images/explore1.png)

## Mean Salary Based On Country
![plot](./images/explore2.png)

## Mean Salary Based On Experience
![plot](./images/explore3.png)

## Data
Download the 2023 survey results from https://survey.stackoverflow.co/ (ODbL licence; "Data & files" links to the GitHub archive) and put `survey_results_public.csv` in `data_2023/`. The data is not stored in this repo.

## Train and evaluate
    python train_model.py

Splits the data 80/20, picks hyper-parameters by 5-fold CV on the training part, and reports RMSE / MAE / R² on the **held-out test set** next to a mean-salary baseline. It writes `saved_steps.pkl` (used by the app) and `metrics.json`. Models: Linear Regression, Decision Tree and Random Forest (GridSearchCV), with one-hot encoded country and education.

Note: earlier versions of this project measured error on the training data, which is over-optimistic (an unpruned tree or forest nearly memorises it). All reported errors now come from the held-out test set.

## Tests
    pip install pytest
    python -m pytest -q

Tests use a small synthetic survey in the real column format, so they run without the download.

## Create a virtual environment:
    python -m venv .venv

## To activate the virtual environment:
    .venv\Scripts\activate.bat

## Install the required libraries:
    pip install -r requirements.txt

## To run the app
    streamlit run app.py

