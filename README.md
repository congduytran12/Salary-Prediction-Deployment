# Build A Salary Prediction Web App With Streamlit

[![tests](https://github.com/congduytran12/Salary-Prediction-Deployment/actions/workflows/tests.yml/badge.svg)](https://github.com/congduytran12/Salary-Prediction-Deployment/actions/workflows/tests.yml) [![lint](https://github.com/congduytran12/Salary-Prediction-Deployment/actions/workflows/lint.yml/badge.svg)](https://github.com/congduytran12/Salary-Prediction-Deployment/actions/workflows/lint.yml)

**Live app:** https://congduytran12-salary-prediction.streamlit.app (its Explore page reads the small tables in `explore_data/`, see [Explore page data](#explore-page-data)).

Build a Machine Learning web application from scratch in Python with Streamlit. We use real world data to build a machine learning model. Firstly, we analyze the data and build our model, then we build the web app using streamlit.

## Stackoverflow Survey Data:
* https://survey.stackoverflow.co/  
* https://insights.stackoverflow.com/survey

## Prediction Example
The app returns an estimate and a likely range (10th to 90th percentile of similar survey answers), not just one number.

![plot](./images/predict.png)

The Explore page charts medians (a few very high salaries move a mean a lot) for every survey year or for all years together; see [Explore page data](#explore-page-data) for where the numbers come from.

## Respondents by Country
![Bars: the ten countries with the most respondents and the rest as Other, with their share](./images/explore1.png)

## Median Salary by Country
![Bars: median salary of each country with enough respondents](./images/explore2.png)

## Median Salary by Experience
![Line: median salary by years of professional experience, rising with experience](./images/explore3.png)

## Median Salary by Job Type
![Bars: median salary of each job type](./images/explore4.png)

## Median Salary by Survey Year
![Line: median salary of each survey year](./images/explore5.png)

## Data
Stack Overflow Developer Survey 2011-2026 (ODbL licence, from https://github.com/StackExchange/Survey). Download it (about 1.5 GB, not stored in the repo):

    python download_data.py

Files go to `data/survey_results_<year>.csv`. The survey changed a lot over 16 years, and `salary_data.py` maps every year to the same columns (Year, Country, EdLevel, YearsCodePro, Role, eight language flags, Salary in USD per year):

| Years | Salary | Experience | Education | Who is kept |
|---|---|---|---|---|
| 2011-2014 | answer range, midpoint | range (the files hold them as spreadsheet dates, decoded here) | not asked, stored as "Not reported" | non-students with a salary answer (no employment question) |
| 2015-2016 | answer range, midpoint | range, midpoint | only through "computer-science degree" training answers | employed full-time |
| 2017-2021 | numeric, converted to USD by the survey | range (2017-18) or years | formal education | employed full-time |
| 2022-2026 | numeric (`ConvertedCompYearly`) | years (`WorkExp` from 2025) | formal education | employed full-time |

Job type (`Role`) and languages come from different questions in each year ("Occupation", "DevType", "Role"; "languages you are proficient in", "LanguageHaveWorkedWith", ...). `Role` is one of 10 coarse groups (several answers are reduced by priority: Management, Data & ML, DevOps / Admin, Architect, Mobile, Full-stack, Back-end, Front-end, Desktop / Embedded; back-end plus front-end counts as Full-stack; no answer is "Other"). The languages are 0/1 flags for Python, JavaScript, TypeScript, Java, C#, C++, PHP and Go. Share of a language differs by year (for example TypeScript is almost absent before 2017) and 2026 reports fewer languages per person, which the `Year` feature absorbs.

Other cleaning: salaries between $10k and $250k; country names unified (e.g. "United States" and "United States of America"), regions and "prefer not to say" dropped; countries with at least 1,000 responses over all years kept. That leaves 274,338 rows from 38 countries.

Limits to keep in mind: range answers are replaced by their midpoint (open ends: "less than X" becomes X/2, "more than X" 1.25 X, experience "11+" 13 years), so 2011-2016 salaries are coarser than later ones; the 2015-2016 education is only known for computer-science degrees; 2011-2014 may include part-time and freelance workers. The `Year` feature lets the model learn these differences.

### Explore page data
The Explore page does not read the 1.5 GB survey. It reads four small tables in `explore_data/` (`country.csv`, `experience.csv`, `role.csv`, `year.csv`): for every survey year and for all years together, the number of respondents and the **median** salary of each country, experience band (<1, 1-2, 3-4, 5-9, 10-14, 15-19, 20-29 and 30+ years), job type and survey year. Medians are used because a few very high salaries move a mean a lot, and groups with fewer than 30 respondents are not charted. When the tables are missing, the page aggregates local survey files instead, and shows a notice if it has neither.

Build or refresh the tables, then commit `explore_data/`:

    python download_data.py          # once, about 1.5 GB
    python build_explore_data.py

or run the `build-explore-data` workflow in the repository's Actions tab: it downloads the survey on GitHub, builds the tables and pushes them to a new branch, from which you open a pull request. The tables are aggregates computed from the Stack Overflow Developer Survey, so its ODbL licence and attribution (see above) apply to them as well.

## Train and evaluate
    python train_model.py

Pools all years (`Year` is a feature, so the model follows salary trends), splits 80/20, picks hyper-parameters by 3-fold CV on the training part only, and reports error on the **held-out test set** next to a mean-salary baseline. A second, forward-looking check trains on 2011-2025 and tests on 2026. It writes `saved_steps.pkl.gz` (used by the app, about 2 MB) and `metrics.json`. Models: Linear Regression, Decision Tree and Random Forest (GridSearchCV, one-hot encoded country, education and job type) and Gradient Boosting (`HistGradientBoostingRegressor`, country, education and job type as native categorical features, early stopping on a validation part of the training rows). Year, experience and language flags are numeric. The deployed model is whichever of Decision Tree and Gradient Boosting has the lower cross-validated RMSE (never the test score); only these two give a salary range. Training takes about 15 minutes on two CPU cores. The Random Forest grid only has large leaves (150 samples or more) so the saved file stays small; with smaller leaves the forest is a little more accurate (test RMSE about 31,400) but the file grows to about 10 MB.

## Results (219,470 train / 54,868 test rows; salaries in USD per year)

| Model | Train RMSE | Test RMSE | Test MAE | Test R² | 2026 RMSE (trained on 2011-25) | 2026 R² |
|---|---|---|---|---|---|---|
| Baseline (mean salary) | 49,125 | 49,180 | 38,594 | -0.00 | 57,785 | -0.16 |
| Linear Regression | 32,168 | 32,174 | 22,757 | 0.57 | 38,088 | 0.50 |
| Decision Tree | 29,730 | 30,581 | 21,222 | 0.61 | 35,938 | 0.55 |
| Random Forest | 30,379 | 30,562 | 21,306 | 0.61 | 36,024 | 0.55 |
| Gradient Boosting (selected, deployed) | 28,802 | 29,563 | 20,335 | 0.64 | 34,534 | 0.59 |

The selected Gradient Boosting model (lowest cross-validated error) is off by about $20,335 on average (MAE) and explains about 64% of the variance. Compared with the Decision Tree that is 3.3% lower test RMSE (30,581 to 29,563) and 2.5% lower on 2026; the gain is real but modest, because most of the remaining error is salary differences between similar developers that these answers cannot explain. The 2026 column shows the cost of predicting a new year from older ones (the 2026 rows are 8,934 rows from the same 38 countries).

### Prediction range
A single number hides how much salaries of similar developers differ. The deployed model (`salary_model.BoostedModel`) has two extra boosters trained for the 10th and 90th percentile of salary, and the app shows that range next to the estimate. Checked on data it did not see, the real salary falls inside the range 78.5% of the time on the test set (nominal 80%, mean width $61,775) and 78.9% for 2026 when trained on earlier years (mean width $77,460). The range is wide because salaries of similar developers really differ a lot; it is a guide, not a guarantee.

### Why this estimate?
After "Calculate salary" the expander "Why this estimate?" takes the estimate apart (`salary_explain.py`). For the boosted model the changes are sampled Shapley values: the answers are added in 48 random orders (24 plus their reverses, fixed seed, so the page is repeatable), each time starting from the average prediction for 40 typical survey answers and replacing one answer at a time by yours. The change each answer causes is averaged over the orders, so the average plus the changes equals the estimate exactly, but each single change is an approximation of the true Shapley value. A decision tree can still be explained exactly by its path (also in `salary_explain.py`). Changes under $0.5 are not listed. The chart below shows the estimate for 0 to 30 years of experience with the other answers unchanged. The changes describe this model, not a causal effect (more experience does not by itself cause a country's pay level).

Note: earlier versions of this project measured error on the training data, which is over-optimistic (an unpruned tree or forest nearly memorises it). All errors above come from data the models did not see.

## Keeping the hosted app awake
Streamlit Community Cloud puts an app to sleep after 12 hours without a visitor, and the next visitor has to click "Yes, get this app back up!". The `keep-awake` workflow (`.github/workflows/keep-awake.yml`) opens the app in a headless browser every 5 hours with `tools/keep_awake.py` and clicks that button if the sleep screen is showing. A plain HTTP request is not enough: only a browser session counts as a visit.

- It visits `https://congduytran12-salary-prediction.streamlit.app`; set the repository variable `APP_URL` to use another address.
- If the app is not up after 4 minutes the run fails (GitHub can email you about failed runs, depending on your notification settings), and a screenshot of what the browser saw is attached to the run.
- GitHub switches scheduled workflows off after 60 days without a commit to the repository; push a commit or re-enable the workflow in the Actions tab.
- To run it yourself: `pip install playwright && playwright install chromium && python tools/keep_awake.py <app url>`.

## Tests
    pip install pytest
    python -m pytest -q

The explanation tests use the committed `saved_steps.pkl.gz`. The data tests, including those for the Explore tables and page, use small synthetic surveys in each year's real column layout, so they run without the download. The tests of `tools/keep_awake.py` need Playwright and a browser (`pip install playwright && playwright install chromium`, or set `CHROME_PATH`) and are skipped without them.

## Create a virtual environment:
    python -m venv .venv

## To activate the virtual environment:
    .venv\Scripts\activate.bat

## Install the required libraries:
    pip install -r requirements.txt

## To run the app
    streamlit run app.py

