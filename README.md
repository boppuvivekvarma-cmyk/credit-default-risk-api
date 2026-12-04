# ClearPath: Credit Default Risk Prediction with Cost-Sensitive Decisions

Educational FastAPI and scikit-learn project for the official problem: predict next-month credit default from financial and repayment history, compare classifiers, and select a decision threshold using an explicit assumed cost matrix. This is a historical-data demonstration, **not** a customer credit score or lending tool.

Live app: https://credit-default-risk-api-vivek.onrender.com/

The customer page includes a complaint box for feedback about this educational app. Visitors select an issue, describe it, and receive a reference after `POST /complaints` saves the submission. It is not a bank support channel; visitors should not include account numbers or other personal information. The deployed complaint box requires `DATABASE_URL` pointing to PostgreSQL. Render's free PostgreSQL database expires after 30 days, so long-term use requires a persistent database plan or migration before expiry.

Each six-month timeline row has **Update** and **Report**. For a sample ID, Update asks for proposed bill and paid amounts plus a reason, then saves a pending correction request in PostgreSQL. The sample result stays unchanged until an authorized demo reviewer approves the request. Approved amounts are stored as an overlay; the historical dataset file is never overwritten. The visitor can check status using the returned `CR-` reference. For manually entered details, the row action is **Edit** and recalculates the estimate without saving the entries. Report opens the complaint box with that month identified. This is a demo workflow, not a real bank service; there is no customer identity verification or connection to a bank's core records.

Demo reviewer routes: `GET /review/correction-requests` lists pending requests and `POST /review/correction-requests/{reference}` accepts `{"decision":"approved"|"rejected","note":"..."}`. Both require the `X-Review-Key` header matching the server-only `REVIEW_API_KEY` environment variable. Keep that key out of source control and the customer page. A reviewer must verify any proposed correction before approving it. `GET /correction-requests/{reference}` returns only the status and reviewer note for the holder of the unguessable reference. A production bank system would also need authenticated customers, document evidence, audit controls, and actual staff integration.

The public deployment currently has no reviewer key by the project owner's choice. Correction requests can be recorded but remain pending; the customer page states this. No request goes to a real bank.

Faculty evidence dashboard: https://credit-default-risk-api-vivek.onrender.com/research

Bank employee workflow preview: https://credit-default-risk-api-vivek.onrender.com/employee-demo

The separate employee preview shows a paged queue of historical sample IDs, a selected record's six-month bills and payments, the saved model review flag, and measured validation cost evidence. `GET /employee-demo/cases` scores a page of real dataset rows; the preview does not use invented risk values. It is read-only and does not replace the customer page yet. It is an academic decision-support demonstration, not an authenticated bank staff system or a tool for real lending decisions.

API docs: https://credit-default-risk-api-vivek.onrender.com/docs

Source: https://github.com/boppuvivekvarma-cmyk/credit-default-risk-api

## Data and license

Source: [Yeh, *Default of Credit Card Clients*, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), CC BY 4.0. It has 30,000 historical Taiwan records; 6,636 (22.12%) have next-month default. The workbook is read with `pandas.read_excel(..., header=1, engine='xlrd')`. Its original ID is excluded from the model. Six months are available, but this demonstrator uses the three most recent months to keep the record view concise. Sex, age, marital status, and education are excluded from prediction; some are used for aggregate auditing after selection. Bill and payment amounts are NT dollars in the source. **Cost units are hypothetical, not currency.**

## Two six-month checking options

The main page now offers **Dataset ID** and **Enter six months**. Both use the same separately trained `model_6month.pkl` pipeline. Dataset ID looks up an original UCI ID (1–30,000) from a read-only SQLite file and scores its six-month inputs live; ID is never a feature. The manual option accepts a credit limit and six bill and six payment amounts. It sends them to `POST /six-month/predict` for calculation and does not save them. Both return an estimated next-month default probability and the cost-based review flag. They do **not** return an official credit score.

The six-month model omits repayment-status codes because a person usually cannot infer those codes reliably from bill and payment amounts alone. Its measured ranking performance is lower than the earlier three-month model that used those codes. The customer page keeps technical results out of the interface; they remain here and in the methodology. Amounts in the UCI source are NT dollars. The customer page converts displayed records to approximate INR at a fixed **1 TWD = ₹2.81**, based on a [2 December 2026 reference rate](https://www.xe.com/en-us/currencyconverter/convert/?Amount=1&From=TWD&To=INR). Manual INR entries are divided by 2.81 before scoring. This is a display and input conversion, not retraining or validation for Indian customers. The conversion rate is not updated live. This remains a classroom demonstration rather than a customer banking service.

| Six-month model metric | Validation | Held-out test |
| --- | ---: | ---: |
| Selected classifier | Random Forest | Random Forest |
| Review threshold | 11% | 11% (frozen) |
| PR-AUC | 0.4553 | 0.4591 |
| ROC-AUC | 0.7352 | 0.7329 |
| Default recall | 93.0% | 93.4% |
| Assumed total cost | 8,750,000 | 8,674,000 |

Six-month test confusion matrix: `[[1216, 3457], [88, 1239]]`. The low accuracy at the cost rule (40.9%) reflects many false alarms under the assumed 10:1 missed-default cost. The earlier three-month model and its analysis remain accessible on the separate faculty dashboard and through the original API endpoints.

## Earlier three-month model result

Fixed seed 42, stratified 18,000/6,000/6,000 train/validation/test split. Five classifiers—Logistic Regression, SVM, Decision Tree, Random Forest, and Gradient Boosting—share the splits and training-only preprocessing. SVM probabilities are calibrated on training folds. Each gets a two-candidate, three-fold training cross-validation search for PR-AUC. Model and threshold are selected on validation cost; test is evaluated once afterward. The chosen model is **Gradient Boosting** with a **9% review threshold** on a 0.00–1.00 grid at 0.01 steps. It is chosen for minimum validation cost under the assumptions below; Random Forest has slightly higher validation PR-AUC, and the paired bootstrap interval does not establish a ranking difference.

| Classifier | Three-month validation PR-AUC | Three-month validation cost | Six-month validation PR-AUC | Six-month validation cost |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.4902 | 9,162,000 | 0.3821 | 9,130,000 |
| SVM | 0.4883 | 9,200,000 | 0.3549 | 9,140,000 |
| Decision Tree | 0.5188 | 8,736,000 | 0.4001 | 9,176,000 |
| Random Forest | 0.5537 | 8,574,000 | 0.4553 | **8,750,000** |
| Gradient Boosting | 0.5513 | **8,522,000** | 0.4557 | 8,920,000 |

Costs use each candidate's own validation-selected threshold and the same illustrative cost matrix. Measured [three-month PR curves](docs/precision_recall.png) and [six-month PR curves](docs/six_month_precision_recall.png) are saved with the project.

| Metric | Validation | Held-out test |
| --- | ---: | ---: |
| PR-AUC | 0.5513 | 0.5471 |
| ROC-AUC | 0.7793 | 0.7784 |
| Default recall | 92.4% | 93.2% |
| Precision | 27.4% | 27.3% |
| Accuracy at cost rule | 44.1% | 43.5% |
| Assumed total cost | 8,522,000 | 8,402,000 |

Test confusion matrix (rows actual no-default/default, columns no-flag/flag): `[[1372, 3301], [90, 1237]]`. The majority-class baseline has 77.9% validation accuracy but catches **no defaults**. Accuracy alone is misleading for this problem.

## Cost matrix

| Actual outcome | No flag | Review flag |
| --- | ---: | ---: |
| No default | TN = 0 | FP = 2,000 |
| Default | FN = 20,000 | TP = 0 |

Total assumed cost = `2,000 × FP + 20,000 × FN`. A missed default could mean unpaid exposure; a false alarm could mean unnecessary review or lost goodwill. This 10:1 ratio is an assignment assumption, **not a bank measurement**. On validation data, flag nobody costs 26,540,000; flag everybody costs 9,346,000; a 50% threshold costs 17,940,000; and the selected 9% rule costs 8,522,000. The site's slider, cost matrix, and sensitivity analysis show the resulting tradeoffs.

## Run locally in VS Code PowerShell

With the virtual environment activated and the UCI workbook at the project root as `default of credit card clients.xls`:

```powershell
python -m pip install -r requirements.txt
python train_model.py
python train_model.py --six-month
python -m pytest -q tests/test_project.py
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` for the app and `http://127.0.0.1:8000/docs` for Swagger. The first training command regenerates `model.pkl`, `model_metadata.json`, and `demo_profiles.sqlite3` for the earlier study. The second generates `model_6month.pkl`, `model_6month_metadata.json`, and `six_month_records.sqlite3` for the two new options. The API loads both saved models once; it does not retrain at startup. The raw workbook is not committed to the public repository; download it from the UCI source when retraining elsewhere.

Example API calls:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/api/baselines
Invoke-RestMethod 'http://127.0.0.1:8000/api/cost/optimal?c_fp=2000&c_fn=20000'
$features = @{ LIMIT_BAL=20000; PAY_0=2; PAY_2=2; PAY_3=-1; BILL_AMT1=3913; BILL_AMT2=3102; BILL_AMT3=689; PAY_AMT1=0; PAY_AMT2=689; PAY_AMT3=0 }
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body (@{features=$features} | ConvertTo-Json)
```

## Application and API

The customer page leads with the two six-month options and hides technical details. The separate `/research` faculty dashboard exposes the earlier three-month decision rule, threshold slider, cost matrix, five-model comparison, precision–recall curves, sensitivity, reliability and descriptive group checks. The original sample browser remains in the code for compatibility with its API but is hidden from the customer page. Dataset ID lookup uses six months and never shows a visitor's personal account.

Existing routes remain: `/health`, `/model-info`, `/predict`, `/optimize-threshold`, `/assessment`, `/demo-profiles`, `/demo-profiles/{id}`, `/demo-records/random`, `/demo-records/{id}`, and `/docs`. New evidence routes: `/api/meta`, `/api/model/comparison`, `/api/threshold/sweep`, `/api/cost/optimal`, `/api/cost/sensitivity`, `/api/baselines`, `/api/calibration`, `/api/importance`, and `/api/fairness`. `/predict` has basic per-process rate limiting. The app is same-origin, so cross-origin browser calls are intentionally not enabled. `/assessment` needs `DATABASE_URL` for durable PostgreSQL storage on Render; otherwise Render returns a prediction with `record_saved: false`.

New six-month routes: `GET /six-month/model-info`, `GET /six-month/by-id/{dataset_id}`, and `POST /six-month/predict`. The last two use the same saved pipeline and threshold. Manual six-month requests are not inserted into the assessment database.

The [analysis notebook](notebooks/analysis.ipynb) reads the saved artifact and plots the validation threshold tradeoff. The page retries initial API requests while a sleeping Render instance wakes; no external uptime ping is configured. The raw dataset is not in Git, so retraining requires the licensed workbook from UCI.

To publish a new commit with the already configured Render CLI:

```powershell
git push origin main
render deploys create srv-dbvkflifngtc73cin0fg --commit <commit-sha> --wait --confirm
```

See [pre-upgrade audit](docs/AUDIT.md) and [methodology and limitations](docs/METHODOLOGY.md). The model was not recalibrated or given local SHAP explanations. No real bank suitability, fairness, or current-customer probability is claimed.
