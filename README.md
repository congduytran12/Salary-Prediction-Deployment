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
Stack Overflow Developer Survey 2022-2026 (ODbL licence, from https://github.com/StackExchange/Survey). Download it (about 700 MB, not stored in the repo):

    python download_data.py

Files go to `data/survey_results_<year>.csv`. The survey changed its columns in 2025-2026 (`WorkExp` replaces `YearsCodePro`, `Education` replaces `EdLevel`, `Employed` replaces `Employed, full-time`); `salary_data.py` maps every year to the same schema. Note that `WorkExp` (years of professional work) is close to, but not identical to, `YearsCodePro`.

Filters: full-time employees, salary between $10k and $250k (USD per year, as converted by the survey), countries with at least 1,000 responses over the five years. That leaves 83,717 rows and 20 countries.

## Train and evaluate
    python train_model.py

Pools all years (`Year` is a feature, so the model follows salary trends), splits 80/20, picks hyper-parameters by 3-fold CV on the training part only, and reports error on the **held-out test set** next to a mean-salary baseline. A second, forward-looking check trains on 2022-2025 and tests on 2026. It writes `saved_steps.pkl.gz` (used by the app, about 3.4 MB) and `metrics.json`. Models: Linear Regression, Decision Tree and Random Forest (GridSearchCV), with one-hot encoded country and education.

## Results (66,973 train / 16,744 test rows; salaries in USD per year)

| Model | Train RMSE | Test RMSE | Test MAE | Test R² | 2026 RMSE (trained on 2022-25) | 2026 R² |
|---|---|---|---|---|---|---|
| Baseline (mean salary) | 53,677 | 53,821 | 43,484 | -0.00 | 54,756 | -0.02 |
| Linear Regression | 36,957 | 37,025 | 27,160 | 0.53 | 39,748 | 0.46 |
| Decision Tree | 34,512 | 35,448 | 25,489 | 0.57 | 37,788 | 0.51 |
| Random Forest (selected) | 34,718 | 35,175 | 25,310 | 0.57 | 37,499 | 0.52 |

The selected Random Forest is off by about $25,310 on average (MAE) and explains about 57% of the variance. The remaining error is large because only country, education and experience are used; role, company size and language are not. The 2026 column shows the cost of predicting a new year from older ones.

Note: earlier versions of this project measured error on the training data, which is over-optimistic (an unpruned tree or forest nearly memorises it). All errors above come from data the models did not see.

## Tests
    pip install pytest
    python -m pytest -q

Tests use small synthetic surveys in each year's real column layout, so they run without the download.

## Create a virtual environment:
    python -m venv .venv

## To activate the virtual environment:
    .venv\Scripts\activate.bat

## Install the required libraries:
    pip install -r requirements.txt

## To run the app
    streamlit run app.py

