# Build A Salary Prediction Web App With Streamlit

[![tests](https://github.com/congduytran12/Salary-Prediction-Deployment/actions/workflows/tests.yml/badge.svg)](https://github.com/congduytran12/Salary-Prediction-Deployment/actions/workflows/tests.yml) [![lint](https://github.com/congduytran12/Salary-Prediction-Deployment/actions/workflows/lint.yml/badge.svg)](https://github.com/congduytran12/Salary-Prediction-Deployment/actions/workflows/lint.yml)

**Live app:** https://congduytran12-salary-prediction.streamlit.app (its Explore page reads the small tables in `explore_data/`, see [Explore page data](#explore-page-data)).

Build a Machine Learning web application from scratch in Python with Streamlit. We use real world data to build a machine learning model. Firstly, we analyze the data and build our model, then we build the web app using streamlit.

## Stackoverflow Survey Data:
* https://survey.stackoverflow.co/  
* https://insights.stackoverflow.com/survey

## Prediction Example
The app returns an estimate and a salary range that is built to contain the real salary of about 80% of developers, not just one number. The deployed model's estimate never goes down when you add years of experience and keep the other answers. Both hold for the gradient booster that is deployed here; the fallback decision tree has neither, and the page and `train_model.py` say so if a retraining ever deploys it (see [Prediction range](#prediction-range)).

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

Pools all years (`Year` is a feature, so the model follows salary trends), splits 80/20, picks hyper-parameters by 3-fold CV on the training part only, and reports error on the **held-out test set** next to a mean-salary baseline. A second, forward-looking check trains on 2011-2025 and tests on 2026. It writes `saved_steps.pkl.gz` (used by the app, about 2 MB) and `metrics.json`. Models: Linear Regression, Decision Tree and Random Forest (GridSearchCV, one-hot encoded country, education and job type) and Gradient Boosting (`HistGradientBoostingRegressor`, country, education and job type as native categorical features, early stopping on a validation part of the training rows, and a monotone constraint: more years of experience never lower the estimate). Year, experience and language flags are numeric. The deployed model is whichever of Decision Tree and Gradient Boosting has the lower cross-validated RMSE (never the test score); only these two give a salary range. Training takes about 30 minutes on two CPU cores (33 minutes the last time). The Random Forest grid only has large leaves (150 samples or more) so the saved file stays small; with smaller leaves the forest is a little more accurate (test RMSE about 31,400) but the file grows to about 10 MB.

## Results (219,470 train / 54,868 test rows; salaries in USD per year)

| Model | Train RMSE | Test RMSE | Test MAE | Test R² | 2026 RMSE (trained on 2011-25) | 2026 R² |
|---|---|---|---|---|---|---|
| Baseline (mean salary) | 49,125 | 49,180 | 38,594 | -0.00 | 57,785 | -0.16 |
| Linear Regression | 32,168 | 32,174 | 22,757 | 0.57 | 38,088 | 0.50 |
| Decision Tree | 29,730 | 30,581 | 21,222 | 0.61 | 35,938 | 0.55 |
| Random Forest | 30,379 | 30,562 | 21,306 | 0.61 | 36,024 | 0.55 |
| Gradient Boosting (selected, deployed) | 29,016 | 29,644 | 20,384 | 0.64 | 34,614 | 0.58 |

The selected Gradient Boosting model (lowest cross-validated error) is off by about $20,384 on average (MAE) and explains about 64% of the variance. Compared with the Decision Tree that is 3.1% lower test RMSE (30,581 to 29,644) and 3.7% lower on 2026 (35,938 to 34,614); the gain is real but modest, because most of the remaining error is salary differences between similar developers that these answers cannot explain. The model is trained with the constraint that more years of experience never lower the estimate, which costs about 0.2% of RMSE (see [Prediction range](#prediction-range); the unconstrained model that was deployed before had a test RMSE of 29,563). The 2026 column shows the cost of predicting a new year from older ones (the 2026 rows are 8,934 rows from the same 38 countries).

### Prediction range
A single number hides how much salaries of similar developers differ, so the app also shows a range that is built to contain the real salary of about 80% of developers. The deployed model (`salary_model.BoostedModel`) trains two more boosters, for the 10th and the 90th percentile of salary, on 80% of the training rows. The other 20% are kept out: they measure how far the real salary falls outside that range, and the range is moved outwards (or inwards) by that one number. This is conformalized quantile regression (Romano, Patterson and Candès, 2019): for a developer drawn like the training rows, the real salary then falls inside with probability at least 80%.

Checked on rows the model did not see, the real salary is inside the range for **80.1%** of the test set (nominal 80%, mean width $62,533) and for **79.2%** of 2026 when trained on 2011-2025 (mean width $78,700). The 80% is for rows in general, not for every group; on the test set the share is 79.1% to 81.6% across experience bands (in the committed run; its bands left out the 457 of 54,868 test rows whose experience lies between two bands, such as 2.5 or 5.5 years, and the bands now touch, so a new `python train_model.py` counts every row), 79.5% to 81.7% in the 8 most frequent countries and 78.1% (2026) to 82.9% (2013) across survey years (`metrics.json`, `interval`). 2026 comes out a little under 80% because salaries drift from one year to the next, which the guarantee does not cover. Before this change the range was the raw output of the two boosters, which held for 78.5% of the test set and 78.9% of 2026 in the one training run that was deployed (78.6% and 78.8% on average over five seeds, in the table below). The range is wide because salaries of similar developers really differ a lot; it is a guide, not a guarantee, and for one particular profile the real share can be higher or lower. The page shows the range exactly as the model gives it: it is not stretched to contain the estimate, which would change the share measured here, so for a few profiles the estimate lies outside the range and the page says so. Estimates and ranges are cut to the salaries the survey data can contain ($10,000 to $250,000).

**Which model keeps these promises.** Only the gradient booster. If a retraining deployed the decision tree instead (it is chosen only when its cross-validated RMSE is lower), its range (`salary_model.IntervalTree`) would be the 10th to 90th percentile of the salaries of the training rows in the same leaf, with no calibration, and its estimate would not be constrained in experience, so it could fall when years are added. Each model class states which promises it keeps (`calibrated`, `monotone_in_experience`): the page then describes a range that is not calibrated as such instead of promising 80%, and `python train_model.py` prints a note. A model saved before the range was calibrated is treated the same way.

**Experience.** The estimate of the deployed model never falls when years of experience are added and the other answers stay the same (`monotonic_cst` on `YearsCodePro`): for 300 test profiles followed from 0 to 40 years, its largest fall between two neighbouring years is $0. The two ends of the range are not strictly bound by it: scikit-learn recomputes the leaf values of a percentile booster after each tree, which can bend the constraint a little, and the same check finds falls of up to $912 for the low end and $1,778 for the high end (`interval.experience_check` in `metrics.json`).

#### What was tried
`tools/compare_variants.py` fits the variants below on the same splits for five seeds and writes every run to `metrics_variants.json` (random 80/20 splits) and `metrics_variants_forward.json` (train on 2011-2025, test on 2026); `python tools/compare_variants.py --summary metrics_variants.json` prints the tables again without the survey data. The numbers are the mean ± the standard deviation over the five seeds (percentage points for the shares). The interval score (Gneiting and Raftery, 2007) is the width of the range plus ten times how far a real salary falls outside it, averaged; lower is better, and a narrow range that misses a lot scores badly.

Ranges (the estimate is the constrained one):

| Salary range (10th to 90th percentile boosters) | Inside the range, random split | Mean width | Interval score | Inside the range, 2026 | Mean width | Interval score |
|---|---|---|---|---|---|---|
| Before: boosters without the experience constraint, trained on every training row, used as they are | 78.6% ± 0.2 | $61,640 | 95,690 ± 385 | 78.8% ± 0.2 | $77,400 | 116,340 ± 164 |
| Constrained boosters trained on 80% of the rows, used as they are | 78.7% ± 0.1 | $61,790 | 96,090 ± 376 | 78.7% ± 0.2 | $77,690 | 116,500 ± 249 |
| **Deployed:** the same boosters, moved by the conformal offset (measured on the other 20%) | 80.1% ± 0.1 | $62,510 | 96,070 ± 376 | 79.1% ± 0.2 | $78,140 | 116,480 ± 251 |
| Offset measured on the last training year instead (not deployed) | not run | | | 79.8% ± 0.1 | $79,200 | 119,140 ± 224 |

Estimates (the range of each is the conformal one):

| Estimate trained on | Monotone in experience | Test RMSE | Test MAE | Test R² | Share of profiles whose estimate ever falls with more experience | Average largest one-year fall | 2026 RMSE (trained on 2011-25) | Interval score of the range |
|---|---|---|---|---|---|---|---|---|
| dollars | no | 29,570 ± 135 | 20,320 ± 52 | 0.637 | 100% | $3,840 | 34,540 ± 19 | 95,830 ± 434 |
| dollars | **yes (deployed)** | 29,630 ± 123 | 20,360 ± 45 | 0.636 | 0% | $0 | 34,650 ± 32 | 96,070 ± 376 |
| log dollars | no | 30,020 ± 170 | 19,910 ± 74 | 0.626 | 100% | $3,610 | 35,080 ± 23 | 95,800 ± 441 |
| log dollars | yes | 30,060 ± 155 | 19,950 ± 72 | 0.625 | 0% | $0 | 35,130 ± 37 | 95,900 ± 400 |

The decisions follow this rule: the conformal offset is always used; the monotone constraint is kept if it costs at most 1% of RMSE and 1% of interval score; training on log salary is kept only if the mean interval score improves by 2% or more in every seed and the MAE is not more than 1% worse.

- **Conformal offset: kept.** With the same boosters it moves the share of real salaries inside the range from 78.7% to 80.1% (random split) and from 78.7% to 79.1% (2026). It does not make the range sharper: the interval score stays at about 96,000 and the range is $720 wider on average, so the gain is that "80%" is now about right.
- **Monotone constraint: kept.** It costs 0.2% of RMSE (29,570 to 29,630) and 0.25% of interval score (95,830 to 96,070), and removes every fall of the estimate (the unconstrained estimate falls at least once between 0 and 40 years of experience for essentially every profile; the average of the largest one-year fall is $3,840). Together with the offset the range is 1.4% wider than before ($61,640 to $62,510) and its interval score 0.4% higher (95,690 to 96,070; seed-to-seed spread about 380), so what is gained is the stated level and a curve that makes sense, not sharpness.
- **Log salary: not adopted.** The interval score improves by 0.03% (far from the 2% bar) and the MAE by 2.0% (20,320 to 19,910), but the RMSE is 1.5% worse (29,570 to 30,020). Multiplying the back-transformed estimate by Duan's smearing factor, so that it estimates the mean and not a median-like value, gives RMSE 29,730 and MAE 20,390: the RMSE gap shrinks to 0.5% and the MAE advantage disappears.
- **Offset from the last training year (2026 check only): not adopted.** It reaches 79.8% in 2026, but trained on less data and calibrated on a single year it gives a wider range and a worse interval score (119,140 against 116,480), and the app is trained on every year.

### Why this estimate?
After "Calculate salary" the expander "Why this estimate?" takes the estimate apart (`salary_explain.py`). For the boosted model the changes are sampled Shapley values: the answers are added in 48 random orders (24 plus their reverses, fixed seed, so the page is repeatable), each time starting from the average prediction for 40 typical survey answers and replacing one answer at a time by yours. The change each answer causes is averaged over the orders, so the average plus the changes equals the estimate exactly, but each single change is an approximation of the true Shapley value. A decision tree can still be explained exactly by its path (also in `salary_explain.py`). Changes under $0.5 are not listed. The chart below shows the estimate for 0 to 30 years of experience with the other answers unchanged. Because the estimate is constrained, this curve never goes down. The changes describe this model, not a causal effect (more experience does not by itself cause a country's pay level).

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

The explanation tests use the committed `saved_steps.pkl.gz`. The tests of the salary range, of the experience constraint and of `tools/compare_variants.py` fit small boosters on the same synthetic surveys. The data tests, including those for the Explore tables and page, use small synthetic surveys in each year's real column layout, so they run without the download. The tests of `tools/keep_awake.py` need Playwright and a browser (`pip install playwright && playwright install chromium`, or set `CHROME_PATH`) and are skipped without them.

## Create a virtual environment:
    python -m venv .venv

## To activate the virtual environment:
    .venv\Scripts\activate.bat

## Install the required libraries:
    pip install -r requirements.txt

## To run the app
    streamlit run app.py

