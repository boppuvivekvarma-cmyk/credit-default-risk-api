# ClearPath: Credit Default Risk Prediction with Cost-Sensitive Decisions

Educational FastAPI and scikit-learn project for the official problem: predict next-month credit default from financial and repayment history, compare classifiers, and select a decision threshold using an explicit assumed cost matrix. This is a historical-data demonstration, **not** a customer credit score or lending tool.

Live app: https://credit-default-risk-api-vivek.onrender.com/

API docs: https://credit-default-risk-api-vivek.onrender.com/docs

Source: https://github.com/boppuvivekvarma-cmyk/credit-default-risk-api

## Data and license

Source: [Yeh, *Default of Credit Card Clients*, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), CC BY 4.0. It has 30,000 historical Taiwan records; 6,636 (22.12%) have next-month default. The workbook is read with `pandas.read_excel(..., header=1, engine='xlrd')`. Its original ID is excluded from the model. Six months are available, but this demonstrator uses the three most recent months to keep the record view concise. Sex, age, marital status, and education are excluded from prediction; some are used for aggregate auditing after selection. Bill and payment amounts are NT dollars in the source. **Cost units are hypothetical, not currency.**

## Measured result

Fixed seed 42, stratified 18,000/6,000/6,000 train/validation/test split. Four classifiers share the splits and training-only preprocessing. Each gets a two-candidate, three-fold training cross-validation search for PR-AUC. Model and threshold are selected on validation cost; test is evaluated once afterward. The chosen model is **Gradient Boosting** with a **9% review threshold** on a 0.00–1.00 grid at 0.01 steps. It is chosen for minimum validation cost under the assumptions below; Random Forest has slightly higher validation PR-AUC, and the paired bootstrap interval does not establish a ranking difference.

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
python -m pytest -q tests/test_project.py
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` for the app and `http://127.0.0.1:8000/docs` for Swagger. Training generates `model.pkl` (pipeline, threshold, scores and metadata), `model_metadata.json` (readable summary), and `demo_profiles.sqlite3` (anonymous demo inputs). The API loads the saved model once; it does not retrain at startup. The raw workbook is not committed to the public repository; download it from the UCI source when retraining elsewhere.

Example API calls:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/api/baselines
Invoke-RestMethod 'http://127.0.0.1:8000/api/cost/optimal?c_fp=2000&c_fn=20000'
$features = @{ LIMIT_BAL=20000; PAY_0=2; PAY_2=2; PAY_3=-1; BILL_AMT1=3913; BILL_AMT2=3102; BILL_AMT3=689; PAY_AMT1=0; PAY_AMT2=689; PAY_AMT3=0 }
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body (@{features=$features} | ConvertTo-Json)
```

## Application and API

The page leads with the selected decision rule, threshold slider, assumed cost matrix, model comparison with bootstrap intervals, sensitivity, reliability and descriptive group checks. A separate sample browser loads one of 6,000 held-out historical input records at random or by anonymous demo ID; it can also show three hand-picked examples. The ID only locates the record; the trained model computes its result from recorded features. It never shows a visitor's personal account.

Existing routes remain: `/health`, `/model-info`, `/predict`, `/optimize-threshold`, `/assessment`, `/demo-profiles`, `/demo-profiles/{id}`, `/demo-records/random`, `/demo-records/{id}`, and `/docs`. New evidence routes: `/api/meta`, `/api/model/comparison`, `/api/threshold/sweep`, `/api/cost/optimal`, `/api/cost/sensitivity`, `/api/baselines`, `/api/calibration`, `/api/importance`, and `/api/fairness`. `/predict` has basic per-process rate limiting. The app is same-origin, so cross-origin browser calls are intentionally not enabled. `/assessment` needs `DATABASE_URL` for durable PostgreSQL storage on Render; otherwise Render returns a prediction with `record_saved: false`.

The [analysis notebook](notebooks/analysis.ipynb) reads the saved artifact and plots the validation threshold tradeoff. The page retries initial API requests while a sleeping Render instance wakes; no external uptime ping is configured. The raw dataset is not in Git, so retraining requires the licensed workbook from UCI.

To publish a new commit with the already configured Render CLI:

```powershell
git push origin main
render deploys create srv-dbvkflifngtc73cin0fg --commit <commit-sha> --wait --confirm
```

See [pre-upgrade audit](docs/AUDIT.md) and [methodology and limitations](docs/METHODOLOGY.md). The model was not recalibrated or given local SHAP explanations. No real bank suitability, fairness, or current-customer probability is claimed.
