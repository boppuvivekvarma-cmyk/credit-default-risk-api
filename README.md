# Credit Default Risk Prediction with Cost-Sensitive Decisions

This repository is now **ML backend only**. The previous website, employee demo, complaint workflow, and correction workflow have been removed. The root URL returns a short JSON status; Swagger API documentation is at `/docs`.

## What remains

- `train_model.py`: loads the UCI workbook, creates leak-free stratified train/validation/test splits, compares classifiers, chooses a validation cost threshold, and saves trained pipelines.
- `model.pkl`: saved three-month repayment-history model for the original cost-sensitive study.
- `model_6month.pkl`: saved six-month bills-and-payments model. It uses the same pipeline for both entered features and historical dataset ID lookup.
- `main.py`: small FastAPI inference and evaluation API. It loads saved models once at startup.
- `six_month_records.sqlite3`: historical UCI feature rows for dataset ID lookup. The ID is **not** a model input.
- `model_metadata.json` and `model_6month_metadata.json`: readable saved evaluation summaries.

The dataset is historical Taiwan credit-card data. The outputs are educational default-risk estimates, **not** official credit scores or lending decisions. The 2,000/20,000 false-alarm/missed-default cost units are illustrative.

## Run locally (PowerShell, from this folder)

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for the available endpoints. To retrain, put `default of credit card clients.xls` beside `train_model.py`, then run:

```powershell
.\venv\Scripts\python.exe train_model.py
.\venv\Scripts\python.exe train_model.py --six-month
```

The raw workbook is kept locally but excluded from the public repository. To test the backend:

```powershell
.\venv\Scripts\python.exe -m pytest tests/test_project.py -q
```

## Key endpoints

- `GET /health`: loaded-model status.
- `POST /predict`: three-month model, expects `features` with the exact names in `GET /model-info`.
- `POST /six-month/predict`: six-month model, expects names in `GET /six-month/model-info`.
- `GET /six-month/by-id/{dataset_id}`: look up one historical sample, IDs 1–30,000.
- `POST /optimize-threshold`: recalculate the original model's best validation threshold for supplied costs.
- `GET /threshold-sweep`: saved validation threshold-versus-cost data.
- `GET /model-info` and `GET /six-month/model-info`: measured comparisons and evaluation results.

The original saved six-month artifact contains its selected threshold and metrics, but not validation probabilities for recalculating it at new costs. A future retrain with the current training script will save those probabilities. No metrics are fabricated.
