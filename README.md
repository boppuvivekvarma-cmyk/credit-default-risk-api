# Credit Default Risk Prediction with Cost-Sensitive Decisions

An educational bank-officer review demo using a saved credit-default model, a FastAPI backend, and a plain HTML/CSS/JavaScript interface. The UCI Default of Credit Card Clients dataset is historical Taiwan credit-card data. **Use anonymized teaching records only.** This is not an official credit score or automated lending decision.

Presentation guides: [ML review questions](docs/ML_REVIEW.md) and [web application architecture and questions](docs/WEB_APP_REVIEW.md).

## Run locally

From the project folder with your Python environment active:

```powershell
python -m pip install -r requirements.txt
python -m src.train
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` for the employee app or `http://127.0.0.1:8000/docs` for API documentation. If the saved `models/credit_risk.joblib` is already present, retraining is not required to start the app. Run `python -m pytest -q` for tests.

## Files

- `src/train.py`: reproducible training, model comparison, validation threshold selection and faculty reports.
- `src/data_prep.py`, `src/features.py`: input validation and feature engineering used during training and inference.
- `src/cost.py`: confusion counts, cost curves, policy sensitivity and review priorities.
- `src/reasons.py`: SHAP attributions from the saved predictor; associations, not causes.
- `main.py`: FastAPI endpoints. Loads the saved model once, validates requests, scores accounts and stores results.
- `static/index.html`, `static/style.css`, `static/app.js`: employee interface, charts, forms and CSV downloads.
- `src/storage.py`: optional MySQL persistence for analyzed inputs, latest scores and explicitly saved history.
- `models/credit_risk.joblib`: trained pipeline and validation metadata.
- `tests/`: data, cost, dashboard/API and storage checks.
- `Dockerfile`, `render.yaml`: Render deployment.

## Workflow

The browser sends manual details or a CSV to FastAPI. The API checks the 19 required inputs, converts INR amounts to the model's historical training scale, runs the saved pipeline, assigns a review priority and writes successful analyses to MySQL when configured. ID is used only to find and deduplicate records; it is never a model input. The browser receives real probabilities and displays the six-month history, review queue, policy analysis and optional history. The trained model does not retrain on API startup.

`GET /health`, `GET /api/overview`, `POST /api/predict`, `POST /api/batch`, `POST /api/lookup`, `GET /api/history`, and `POST /api/policy` are documented at `/docs`. `GET /api/sample?count=30` supplies 1–500 anonymized historical practice rows, and `/api/template` provides headings for a blank CSV. CSV money values are INR. Month 1 is most recent.

The model estimates next-month default probability. Routine, manual and priority bands guide an officer's review; they do not approve or reject an application. Cost values are hypothetical units. Approximate INR display uses a fixed 7 Dec 2026 conversion of 1 TWD = ₹2.81; it is not a live exchange rate. Portfolio exposure is N/A because the records lack verified outstanding loan balances.

## MySQL

The deployed service reads `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE`, `ACCOUNT_HASH_SECRET`, and optionally `MYSQL_SSL_CA_PEM` and `MYSQL_SSL_VERIFY_HOSTNAME` from environment variables. For local use, place the same values in a Git-ignored `.secrets.toml` file at the project root, for example:

```toml
MYSQL_HOST = "your-host"
MYSQL_PORT = "3306"
MYSQL_USER = "your-user"
MYSQL_PASSWORD = "your-password"
MYSQL_DATABASE = "your-database"
ACCOUNT_HASH_SECRET = "a-long-private-random-value"
MYSQL_SSL_CA_FILE = "C:/path/to/ca.pem"
```

Never commit credentials. At startup, the app creates `scored_accounts`, `account_inputs`, and `prediction_history`. A successful analysis inserts or updates one output row and its 19 inputs, joined by `account_hash`. Money inputs are stored in INR. The raw customer ID and entire uploaded file are not stored. Explicitly saving a result adds a separate history entry. Without MySQL, records are temporary server memory and are lost on restart.

In FreeDB phpMyAdmin, select the database and use the **Browse** tab on each table. To see inputs and outputs together, run:

```sql
SELECT i.*, s.default_probability, s.review_priority, s.prediction
FROM account_inputs AS i
JOIN scored_accounts AS s USING (account_hash)
ORDER BY i.analyzed_at DESC LIMIT 10;
```

## Faculty evidence

Training produces model comparison, a majority-class baseline, untouched test metrics, precision–recall and calibration plots, and threshold-versus-cost analysis in `reports/`. The employee screen omits ML accuracy and algorithm details. The validation-selected cost threshold uses false-alarm cost 10,000 and missed-default cost 50,000 hypothetical units by default. The saved model was selected before touching the final test set.

The app is a public classroom demo without authentication. It must not be used for real bank records or lending decisions.
