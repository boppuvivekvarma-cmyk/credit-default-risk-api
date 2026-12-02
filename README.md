# Credit Default Risk Prediction with Cost-Sensitive Decisions

Educational model using the UCI Default of Credit Card Clients workbook. The three main files are `train_model.py`, generated `model.pkl`, and `main.py`.

## Customer application

Open the service root (`/`) for the public interface. It has no account, sign-in page, or manual financial form. Visitors can load one of 6,000 anonymous held-out UCI records at random, look one up by demo sample ID, or choose one of three curated examples. FastAPI retrieves the chosen record from the read-only `demo_profiles.sqlite3` database, scores it with `model.pkl`, and shows its probability, review flag, and three-month bill/payment chart. The ID only selects a record; it is not a prediction input. A separate expandable section shows measured model comparisons and the illustrative cost explorer. These examples are not visitors or current bank customers and must not be used to make lending decisions.

`GET /demo-profiles` lists the curated examples; `GET /demo-profiles/{profile_id}` fetches one. `GET /demo-records/random` selects a held-out record and `GET /demo-records/{sample_id}` retrieves it again. None of these routes return a true outcome label. `POST /assessment` remains available for API testing and uses the same saved model as `/predict`. It stores only an anonymous summary (time, model, probability, threshold, review flag), never the submitted financial fields. For local development it uses `assessments.sqlite3`. For durable deployment set `DATABASE_URL` to a PostgreSQL connection string in the hosting service's secret environment variables. The database table is created on startup. Without `DATABASE_URL`, a Render Free deployment returns the prediction with `record_saved: false`; its ephemeral filesystem must not be treated as durable storage. No customer history is displayed because there is no account identity.

## Run in the activated VS Code PowerShell terminal

```powershell
python -m pip install -r requirements.txt
python train_model.py
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Training generates `model.pkl` and `demo_profiles.sqlite3`, then prints the measured model comparison. Open http://127.0.0.1:8000/docs for Swagger. In another terminal, test:

```powershell
$features = @{ LIMIT_BAL=20000; PAY_0=2; PAY_2=2; PAY_3=-1; BILL_AMT1=3913; BILL_AMT2=3102; BILL_AMT3=689; PAY_AMT1=0; PAY_AMT2=689; PAY_AMT3=0; }
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType 'application/json' -Body (@{features=$features} | ConvertTo-Json)
Invoke-RestMethod http://127.0.0.1:8000/optimize-threshold -Method Post -ContentType 'application/json' -Body (@{false_positive_cost=2000;false_negative_cost=20000} | ConvertTo-Json)
```

The workbook is at the project root. Override with `python train_model.py --data 'path\to\file.xls'`. Header row 2 is read with `header=1`. ID is excluded. The script checks the exact source columns, duplicate IDs, and binary target. Only credit limit, three repayment statuses, three bills, and three payments are retained. Invalid limits, delay codes, and negative payment amounts become missing and are imputed from training data. Negative bills are retained because a credit balance is possible. Behavioural features are built from the three most recent historical months. Median imputation and scaling are fitted in the model pipeline only on training folds.

A fixed stratified 60/20/20 train/validation/test split uses seed 42. Three-fold stratified training cross-validation reports mean PR-AUC. Validation cost selects the model and threshold; the test set is evaluated once. The majority-class baseline always predicts no default. The illustrative matrix is `[[TN=0, FP=2000], [FN=20000, TP=0]]`; business cost is `2000*FP + 20000*FN`. The threshold search checks every distinct validation probability and endpoints 0 and 1. `/optimize-threshold` repeats this using stored validation labels and probabilities for supplied costs. It reports an estimated cost reduction from the 0.50 policy. `/predict` continues using the saved default policy until retraining.

`GET /health` checks startup, `GET /model-info` returns measured scores and input schema, `POST /predict` scores one account, and `POST /optimize-threshold` analyzes a new cost assumption. Inputs require all 10 selected source predictors with no extra fields. Risk classification means whether the selected policy flags the account for review; it is not a lending decision.

Accuracy is the share of all correct decisions. Default recall is the share of actual defaults caught. ROC-AUC measures ranking across false-positive rates; PR-AUC emphasizes ranking of defaults under imbalance. Business cost applies the stated error costs at a specific threshold. Brier score measures probability error; lower is better. The data is historical and may not represent current lending or another region. Cost units are hypothetical, and validation cost gains may differ on new customers. Do not deploy for lending without contemporary validation, calibration review, fairness review, and human oversight. Load only a trusted locally generated pickle artifact.

## Mentor deployment demonstration

The model is already trained: `model.pkl` contains the fitted Gradient Boosting pipeline, validation decisions, and measured test scores. Start FastAPI in one PowerShell terminal:

```powershell
cd C:\Users\vivekvarma\Documents\SDC
.\venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

For a temporary public URL, start a second terminal:

```powershell
cd C:\Users\vivekvarma\Documents\SDC
.\tools\cloudflared.exe tunnel --url http://127.0.0.1:8000
```

Copy the printed `https://...trycloudflare.com` URL. The URL is public, changes whenever the tunnel restarts, and works only while both terminals remain open. The quick tunnel is for a class demonstration, not permanent hosting. To test in Postman, import `Credit_Default_Risk.postman_collection.json`, update its `baseUrl` collection variable to the latest tunnel URL, and send each of the four saved requests. In the Postman **Body** tab, POST requests use **raw → JSON**. Save screenshots of the 200 responses and the Postman test results for the mentor.

## Public deployment

Public API: https://credit-default-risk-api-vivek.onrender.com/docs
Public source repository: https://github.com/boppuvivekvarma-cmyk/credit-default-risk-api

The API is deployed as a Docker web service on Render's Free plan. The Docker image includes `main.py`, `train_model.py`, and the saved `model.pkl`, and pins the Python packages used to load the model. Render starts Uvicorn with its assigned port and checks `/health`. The service URL is stable, but Free instances can sleep after inactivity; the first request may take longer while it wakes. The raw `.xls` dataset and local virtual environments are not in the public repository. To retrain elsewhere, obtain the UCI Default of Credit Card Clients workbook and place it at the project root, then run `python train_model.py` after installing `requirements.txt`.

For Postman, import `Credit_Default_Risk.postman_collection.json`; its `baseUrl` points to the Render service. Send the health, model-info, predict, and optimize-threshold requests. The public endpoint is an educational demonstration, not a production lending service.

## Earlier feature-selection study

On the validation split, grouped permutation of repayment status reduced PR-AUC by 0.292; payments by 0.040, bills by 0.029, and credit limit by 0.018. Age (0.0002), sex (-0.0003), and marital status (-0.0001) had negligible effect; education had a small effect (0.0027). The latter four were removed to simplify the customer form. Retraining on the same fixed split selected Random Forest: validation PR-AUC 0.5550 and assumed cost 8,190,000, versus the previous full model 0.5598 and 8,236,000. Untouched test PR-AUC is 0.5564; test cost is 8,518,000. These differences are small and do not prove the reduced model is universally better.

## Calibration, group audit, and decision tradeoff

Training saves a ten-band probability audit and aggregate group results in `model.pkl`; `/model-info` exposes them for the technical section of the site. The current three-month model's held-out test Brier score is 0.1356, below the 0.1723 baseline that predicts the training default rate for everyone; the ten-band expected calibration gap is 0.0061. The model was not recalibrated. These figures describe this historical split and do not guarantee probability quality for current customers. The probability bands remain available for inspection.

Sex, age, and education are **not** prediction inputs. The training script reads them only after model and threshold selection to audit group-level test outcomes. At the selected threshold, test false-positive rates across the three reported education groups range from 65.3% to 80.7%; default recall across the dataset's two sex codes is approximately 93.9% in each. These descriptive gaps need further investigation before real-world use. The dataset's old categories and location limit what this audit can establish; no individual group result is returned by `/predict`.

The cost explorer shows the full assumed matrix, precision, default recall, false alarms, missed defaults, and total validation cost at both 0.50 and the newly optimized threshold. It does not change the saved prediction policy. On the untouched test set, the selected cost threshold produces 94.0% default recall and 42.0% accuracy, versus 35.0% recall and 82.0% accuracy at 0.50. This large false-alarm tradeoff is a consequence of the illustrative 10:1 missed-default-to-false-alarm cost ratio.

## Short customer flow

The model uses the three most recent months only: credit limit; three repayment statuses; three bill amounts; and three payment amounts (10 inputs). The public page retrieves these fields automatically from the preloaded example database; visitors do not enter them. The older 19-input model was measured for comparison during development; its scores are documented above, but it is not deployed. On the same fixed split, the shorter model selected Gradient Boosting. Validation PR-AUC is 0.5511 and illustrative validation cost is 8,484,000, compared with 0.5550 and 8,190,000 for the prior 19-input model. Held-out test PR-AUC is 0.5478 and test cost is 8,404,000, compared with 0.5564 and 8,518,000 previously. The simpler form trades some ranking performance for lower input burden; the small test-cost improvement is not a guarantee on new customers. This is an educational prototype, not a bank product. A real bank would require current data, authorized account-data integration, security, governance, and human review.

## Preloaded historical demo database

`train_model.py` deterministically selects three validation rows after model and threshold selection: one with no recent delay and no review flag, one with one delayed month, and one with repeated delays. It stores only the selected ten model fields and a descriptive label in `demo_profiles.sqlite3`; it does not store names, dataset IDs, demographic fields, or true outcomes. The examples are deliberately selected to contrast patterns and are not representative samples. The packaged database is read-only at inference. It is a **demo database**, not an authorized bank customer database. The public page never claims to show the visitor's account or personal risk. A real bank integration would need its own authenticated data source and governance.

The same training run also packages all 6,000 held-out test input rows under newly assigned sample IDs (`S-0001` through `S-6000`) after final evaluation. The IDs are randomized, anonymous lookup keys, not original UCI IDs or model features. The database stores no target outcomes. Loading two different IDs sends two different recorded feature rows through the saved pipeline; reloading one ID reproduces its result. This is an interactive historical-data demonstration, not a personal credit-risk service.

## Interactive comparison

The customer-facing demonstration first lets a visitor choose a historical example, then shows its three-month bill/payment pattern, plain-language model result, and general items to check on a real account. Model comparison, grouped input importance, example comparison, and the cost explorer are inside a separate expandable project-evaluation section. The cost explorer recomputes a threshold from saved validation labels and probabilities when hypothetical FP/FN costs change, then updates only the comparison flags. The saved `/predict` decision policy and selected-example result do not change. Grouped validation permutation PR-AUC drops describe model-wide reliance, not causality or an explanation of an individual record.
