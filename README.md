# Build A Salary Prediction Web App With Streamlit

Build a Machine Learning web application from scratch in Python with Streamlit. We use real world data to build a machine learning model. Firstly, we analyze the data and build our model, then we build the web app using streamlit.

## Stackoverflow Survey Data:
* https://survey.stackoverflow.co/  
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
Stack Overflow Developer Survey 2011-2026 (ODbL licence, from https://github.com/StackExchange/Survey). Download it (about 1.5 GB, not stored in the repo):

    python download_data.py

Files go to `data/survey_results_<year>.csv`. The survey changed a lot over 16 years, and `salary_data.py` maps every year to the same columns (Year, Country, EdLevel, YearsCodePro, Salary in USD per year):

| Years | Salary | Experience | Education | Who is kept |
|---|---|---|---|---|
| 2011-2014 | answer range, midpoint | range (the files hold them as spreadsheet dates, decoded here) | not asked, stored as "Not reported" | non-students with a salary answer (no employment question) |
| 2015-2016 | answer range, midpoint | range, midpoint | only through "computer-science degree" training answers | employed full-time |
| 2017-2021 | numeric, converted to USD by the survey | range (2017-18) or years | formal education | employed full-time |
| 2022-2026 | numeric (`ConvertedCompYearly`) | years (`WorkExp` from 2025) | formal education | employed full-time |

Other cleaning: salaries between $10k and $250k; country names unified (e.g. "United States" and "United States of America"), regions and "prefer not to say" dropped; countries with at least 1,000 responses over all years kept. That leaves 274,338 rows from 38 countries.

Limits to keep in mind: range answers are replaced by their midpoint (open ends: "less than X" becomes X/2, "more than X" 1.25 X, experience "11+" 13 years), so 2011-2016 salaries are coarser than later ones; the 2015-2016 education is only known for computer-science degrees; 2011-2014 may include part-time and freelance workers. The `Year` feature lets the model learn these differences.

## Train and evaluate
    python train_model.py

Pools all years (`Year` is a feature, so the model follows salary trends), splits 80/20, picks hyper-parameters by 3-fold CV on the training part only, and reports error on the **held-out test set** next to a mean-salary baseline. A second, forward-looking check trains on 2011-2025 and tests on 2026. It writes `saved_steps.pkl.gz` (used by the app, under 1 MB) and `metrics.json`. Models: Linear Regression, Decision Tree and Random Forest (GridSearchCV), with one-hot encoded country and education. Training takes about 15 minutes on two CPU cores. The Random Forest grid only has large leaves (150 samples or more) so the saved file stays small; with smaller leaves the forest is a little more accurate (test RMSE about 31,400) but the file grows to about 10 MB.

## Results (219,470 train / 54,868 test rows; salaries in USD per year)

| Model | Train RMSE | Test RMSE | Test MAE | Test R² | 2026 RMSE (trained on 2011-25) | 2026 R² |
|---|---|---|---|---|---|---|
| Baseline (mean salary) | 49,125 | 49,180 | 38,594 | -0.00 | 57,785 | -0.16 |
| Linear Regression | 33,291 | 33,295 | 23,526 | 0.54 | 39,621 | 0.46 |
| Decision Tree (selected) | 30,860 | 31,543 | 21,941 | 0.59 | 36,914 | 0.53 |
| Random Forest | 31,427 | 31,577 | 22,066 | 0.59 | 36,981 | 0.53 |

The selected Decision Tree (lowest cross-validated error of the three; the forest is practically as good) is off by about $21,941 on average (MAE) and explains about 59% of the variance. The remaining error is large because only country, education and experience are used; role, company size and language are not. The 2026 column shows the cost of predicting a new year from older ones (the 2026 rows are 8,934 rows from the same 38 countries).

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

