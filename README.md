# Credit Default Risk Prediction with Cost-Sensitive Decisions

A small teaching prototype for a bank credit officer. It compares three classifiers, saves **one predictive model**, and uses validation data to choose a review threshold that minimizes *assumed* cost. Individual explanations use SHAP on that saved Random Forest.

The repository kept its original `credit-default-risk-api` name after the earlier FastAPI version was replaced. The current deployment is a **Streamlit application**, with no public API endpoints. Faculty evidence is in [`reports/faculty_report.md`](reports/faculty_report.md), separate from the employee interface.

## Run in VS Code PowerShell

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m src.train
.\venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit prints a local URL, usually `http://localhost:8501`. The training script prints real measured results and writes one model bundle to `models/credit_risk.joblib`. To run tests: `.\venv\Scripts\python.exe -m pytest tests/test_cost.py tests/test_data.py -q`.

For a quick app demonstration, **Review one account** offers a filled one-row CSV and an exact Customer ID search in a CSV uploaded during the current browser session. Search finds the source `ID` without using it as a model input; leading zeros are preserved and duplicate IDs require choosing a CSV row. **Review a file** lets the officer download 10, 30, 50, 100, 250, or 500 sample accounts, or choose a custom count from 1 to 500, then upload that CSV on the same page. The samples in `examples/` contain anonymized UCI records with the 19 required inputs and source `ID`. They omit the known default outcome and demographic fields. These are historical Taiwan records, not bank customer data; the model calculates scores when a file is uploaded.

The manual repayment selector presents **Paid on time**, **Revolving balance / no recorded delay**, and 1–8 months late. It omits the source `-2` status from manual entry to reduce confusion; that source code remains valid in uploaded historical CSVs. Internally, the manual choices map to `-1`, `0`, and `1`–`8` respectively. These statuses are not interchangeable, so the trained model and CSV validation retain their original codes.

## Files and flow

```text
data/credit_default.csv → src/data_prep.py → src/features.py → src/train.py
                                              ↓                  ↓
                                         19 raw inputs     models/credit_risk.joblib
                                              ↓                  ↓
                                    four derived features       app.py
                                                       src/cost.py + src/reasons.py
```

- `src/settings.py`: paths, random seed 42, assumed cost units, and LGD.
- `src/data_prep.py`: validates the converted UCI CSV and uploaded account files, preserves text IDs for exact lookup, cleans category anomalies, and creates stratified 60/20/20 splits.
- `src/features.py`: adds average bill/limit ratio, maximum repayment delay, months delayed, and payment/bill ratio.
- `src/train.py`: compares Logistic Regression, a limited Decision Tree, Random Forest, and three baselines (including `PAY_1 >= 2`). It saves ROC, precision–recall, calibration, threshold and cost reports with the selected model. No hyperparameter search or test-set model selection.
- `src/cost.py`: confusion counts, cost matrix calculations, threshold sweep, review priorities, expected loss, batch scoring, bootstrap cutoff variation, and a manual-review capacity limit.
- `src/reasons.py`: turns the saved Random Forest's SHAP feature contributions into three plain-language points to check. Contributions explain the model output relative to its average prediction; they are not causes or lending reasons.
- `src/dashboard.py`: keeps one latest prediction per account key and calculates session-only dashboard totals. IDs are hashed for display and never enter the model.
- `app.py`: employee-facing Overview Dashboard, Review one account, Review a file, Review policy, Review settings, Prediction history, and Financial assistant pages. The Overview shows six KPIs, risk and prediction distributions, anonymized recent results, and three task links. Officers can search an uploaded CSV by exact ID, upload one row, enter details manually, or download a blank CSV template for a batch. The queue can be filtered by review priority or account ID, selected to inspect six months of bills and payments, and downloaded. The batch page can limit manual-review workload, and the one-account page can show a latest-repayment what-if estimate. It loads the saved bundle and never retrains. Model comparison and accuracy stay in faculty reports, not the employee workflow.
- `tests/`: checks for arithmetic, splits, valid features, excluded fields, valid and invalid CSV uploads, and scored export columns.
- `reports/`: measured CSV tables and plots generated by training, plus a separate faculty report.

`ID` is never a model input. `SEX`, `AGE`, `MARRIAGE`, and `EDUCATION` are also excluded. Repayment statuses, bills, payments, and credit limit are the 19 raw model fields. The original workbook was converted with `pandas.read_excel(..., header=1)` to `data/credit_default.csv`. The CSV is real UCI data, not fabricated data. Month 1 is the most recent month.

## Assumptions and measured result

The cost matrix is TN=0, TP=0, FP=**10,000** units, FN=**50,000** units. These are illustrative values, not bank costs. The selected validation threshold is **0.15**. In the saved run, Random Forest had validation ROC-AUC **0.7853**, average precision **0.5582**, and accuracy **81.9% at threshold 0.50**. At the cost-based threshold, test recall was **77.3%**, accuracy **64.15%**, and assumed cost **33,550,000** units, compared with **45,220,000** at threshold 0.50. This difference is an estimate under the chosen assumptions. See `reports/model_comparison.csv` and `reports/threshold_table.csv` for measured rows.

The validation precision–recall plot (`reports/precision_recall_curves.png`) shows precision against default recall across thresholds. The horizontal prevalence line is about **22.1%**; the selected model's average precision is **0.5582**. The calibration plot (`reports/calibration.png`) compares predicted probabilities with observed default rates in ten equal-count validation groups. Its validation Brier score is **0.1341** (test **0.1352**); lower is better. The largest displayed group gap is about **3.8 percentage points**. This is a diagnostic, not proof of perfect calibration, so no calibration transformation was added. Calibration and model comparison are not shown to employees.

`reports/model_cost_comparison.csv` ranks the three classifiers by their cheapest **validation** cost: Random Forest **32,570,000**, Logistic Regression **34,540,000**, Decision Tree **34,730,000** assumed units. This supports the ROC-AUC-based model choice, but it does not use the test set to choose a model. `reports/threshold_summary.csv` compares the theoretical cutoff **10,000 / (10,000 + 50,000) = 0.1667** with the measured validation minimum **0.15**. The theoretical rule assumes that probability estimates are calibrated and the stated costs fully describe the decision; the validation sweep measures the actual model on historical rows.

Across 200 seeded validation resamples, the best cutoff ranged from **0.13 to 0.19** between the 5th and 95th percentiles; its median was **0.15**. This shows uncertainty from the validation sample, not certainty about future bank records. The range is saved in `reports/threshold_summary.csv` and the model bundle.

The three groups are **Routine review** (green), **Manual review** (amber), and **Priority review** (red), determined by the adjustable low threshold and saved cost threshold. The colours show review urgency, not certainty about a customer or a lending decision. Expected loss uses **PD × LGD × EAD**, with LGD=0.6 and EAD assumed equal to the recorded credit limit. Dataset amounts are in Taiwan dollars. This is a simplified classroom calculation, not a regulatory model. Uploaded CSV files are scored in memory and can be downloaded. With MySQL configured, every successful manual or CSV analysis saves its 19 model inputs in INR and the resulting score and review priority; explicitly saved prediction history is separate. Without MySQL, these remain in the browser session. Raw CSV files and customer IDs are not stored by the app. Use only anonymized demonstration data in any public deployment. The guided assistant offers ten reviewed example questions on estimates, inputs, review bands, record checks, exposure and financial readiness; it does not call an external AI service. It can summarize the last reviewed account's probability and SHAP points from this browser session, but it does not look up bank records. The UCI data has no income or loan-category fields, so the portfolio breakdown uses repayment status from the uploaded file.

The Overview dashboard collects successful predictions from ID search, one-row upload, manual entry, and batch scoring. The six cards count unique analyzed accounts, high/medium/low risk bands, predictions flagged at the saved 0.15 cutoff, and portfolio exposure. The last card is **N/A** because the UCI file does not contain verified outstanding loan balances. Credit limit, a bill amount, and expected loss must not be presented as outstanding exposure. Reprocessing the same ID updates its latest dashboard result; rows without an ID are deduplicated by their 19 model inputs. The recent table shows hashed account references. With MySQL configured, score summaries persist in `scored_accounts` and the corresponding inputs in `account_inputs`; without it, restarting the session clears the dashboard. Prediction history is a separate, optional save-and-compare feature stored in `prediction_history` when MySQL is configured.

The Overview uses a restrained light operations theme with six muted KPI cards, a risk-distribution donut, a predicted-outcome bar chart, and three full-width task links. The charts are built from the session collection; example figures from design references are never hardcoded. Before scoring, the cards show zero and exposure shows N/A. The dashboard-specific styles are in `.streamlit/overview.css` so the other review pages keep their existing appearance.

The app’s manual form, CSV uploads, sample downloads, scored exports, and visible money amounts use **INR**. A fixed **1 TWD = ₹2.81** reference from 7 December 2026 ([XE reference](https://www.xe.com/en-us/currencyconverter/convert/?Amount=1&From=TWD&To=INR)) converts inputs to the saved model’s original TWD training scale and converts results back for display. It is not a live rate or evidence that the historical Taiwan records are Indian customer data. The fixed conversion is a classroom presentation choice; it does not validate the model for Indian banking. CSV headers remain `LIMIT_BAL`, `BILL_AMT1`–`BILL_AMT6`, and `PAY_AMT1`–`PAY_AMT6`, but their amounts must be entered in INR. Assumed FP/FN costs remain abstract cost units, not rupees. Scored downloads return the money columns in INR and include `estimated_loss_inr_approx`.

## Viva Q&A

1. **Why ROC-AUC over accuracy?** About 78% did not default, so predicting no default for everyone already gives about 78% accuracy. ROC-AUC measures ranking across thresholds.
2. **What is a threshold?** The probability cutoff used to flag a record for review.
3. **Why does a missed default cost more?** The teaching assumption treats an unnoticed default as more expensive than a false alarm; actual bank costs would need evidence.
4. **How is the best threshold found?** Calculate FP × 10,000 + FN × 50,000 at validation thresholds 0.01–0.99 and take the minimum.
5. **Why split 60/20/20?** Training fits parameters, validation chooses model and threshold, and test measures the final fixed choice.
6. **What is leakage?** Using validation or test information while fitting preprocessing or the model. Scaling is fitted only in the training pipeline.
7. **Why exclude SEX, AGE, and MARRIAGE?** They are not needed for this payment-history prototype, and excluding them avoids direct use of those sensitive fields. It does not prove the model is fair.
8. **How are individual results explained?** SHAP attributes parts of the saved Random Forest's probability to its input features. The values add to its prediction with a baseline, but they are model explanations, not causes or an automatic lending justification.
9. **What is expected loss?** Default probability multiplied by assumed loss severity and exposure.
10. **What is calibration?** It checks whether predicted probabilities match observed default rates; the validation calibration plot and Brier score are in `reports/`.
11. **What does the three-zone policy do?** It routes low scores, middle scores, and high scores to different provisional review actions.
12. **What are the limitations?** The data are 2005 Taiwan credit cards, not this bank's current loan book. Costs and LGD are assumed; any real use needs validation, monitoring, retraining, and human review.
13. **What does the bootstrap range mean?** Repeated samples of validation rows produced best cutoffs from 0.13 to 0.19 between the 5th and 95th percentiles. It measures sample sensitivity, not a guarantee.
14. **Why is test accuracy about 64% at 0.15?** The cheaper assumed policy flags more accounts, catching 77.3% of defaults but producing more false alarms. Accuracy alone would hide that cost tradeoff.
15. **Why is 0.15 different from theoretical 0.1667?** The theory assumes well-calibrated probabilities and exact costs. The measured optimum uses a finite validation set and a 0.01 threshold grid.
16. **How does the capacity input work?** It raises the routine cutoff until manual reviews fit the requested count. It limits workload but does not find a cost-optimal rule or change priority reviews.
17. **Why is the what-if an estimate, not a cause?** It changes one input and re-scores a historical-pattern model. It does not show that changing an actual repayment would cause the predicted change.

## Function map for the viva

**`src/data_prep.py`**
- `check_values`: rejects missing, invalid, and non-finite model fields.
- `clean_data`: renames the target and latest repayment column, checks values, and normalizes documented category codes.
- `read_customer_csv`: validates uploaded rows and rejects an empty file.
- `lookup_account`: returns exact ID matches, including leading zeros, for a user-selected record.
- `load_data`: reads the real CSV and prints its row count and default rate.
- `split_data`: creates the stratified training, validation, and test sets.

**`src/features.py`**
- `add_features`: creates four payment-history summaries from existing fields.

**`src/train.py`**
- `candidates`: defines the three fixed classifiers.
- `make_pipeline`: keeps feature creation and scaling together with a classifier.
- `metric_row`: measures one model at the standard 0.50 threshold.
- `compare_models`: fits candidates on training data and scores them alongside three baselines on validation.
- `choose_model`: selects the highest validation ROC-AUC, allowing a 0.01 tolerance for simpler Logistic Regression.
- `save_roc_plot`: draws all three validation ROC curves.
- `save_pr_plot`: draws validation precision–recall curves and the default-rate baseline.
- `save_calibration_report`: saves a ten-group reliability plot and Brier score for the selected model.
- `save_cost_plots`: saves threshold-error, threshold-cost, and sensitivity plots.
- `test_summary`: measures the fixed model and threshold on the held-out test set.
- `save_cost_ranking`: ranks candidate models by their minimum validation cost.
- `save_validation_reports`: writes model, threshold, theory, sensitivity, and calibration evidence.
- `save_selected_model`: saves the single predictive model and inference metadata in one bundle.
- `main`: runs training in the correct order and prints the results.

**`src/cost.py`**
- `counts`: counts TP, FP, TN, and FN at a threshold.
- `total_cost`: calculates FP × assumed FP cost + FN × assumed FN cost.
- `threshold_table`: evaluates every validation threshold from 0.01 to 0.99.
- `best_threshold`: finds the cheapest validation threshold.
- `expected_loss`: calculates the simplified PD × LGD × credit-limit estimate.
- `zone`: assigns routine, manual, or priority review without making a lending decision.
- `score_batch`: scores uploaded rows, retains CSV row numbers, and calculates expected loss.
- `sensitivity_table`: repeats threshold selection at five cost ratios.
- `bootstrap_thresholds`: resamples validation rows and reports the 5th, 50th, and 95th percentile best cutoffs.
- `low_cutoff_for_capacity`: raises the routine cutoff until manual-review count fits a chosen limit.

**`src/reasons.py`**
- `feature_label`: turns a numeric feature into readable text.
- `reason_group`: keeps similar delay, bill, and payment observations from repeating.
- `explain_customer`: finds the largest absolute SHAP contributions from distinct feature groups in the saved Random Forest.

**`src/dashboard.py`**
- `account_key`: uses source ID for deduplication or a feature fingerprint when no ID is present.
- `add_predictions`: stores the latest successful score for each account in the browser session.
- `dashboard_counts` and `dashboard_frame`: calculate the six cards and anonymized recent table.

**`app.py`**
- `score`: gets probabilities from the saved Random Forest pipeline.
- `get_shap_explainer`: caches one TreeExplainer for the saved Random Forest.
- `show_probability_meter`: displays a probability bar with its review band.
- `priority_style`: colours the review-priority cell in the uploaded queue.
- `show_priority_legend`: explains the current green, amber, and red cutoffs beside results.
- `show_overview`: offers clear entry points for one-account and file reviews.
- `show_dashboard_analytics`: draws risk and predicted-outcome counts, explains unavailable exposure, and lists recent anonymized results.
- `record_dashboard`: merges successful single and bulk predictions into one session collection.
- `go_to`: changes pages when a workflow button is pressed.
- `customer_inputs`: collects the 19 permitted raw fields.
- `show_single`: accepts one uploaded account or opens manual entry.
- `show_customer_search`: finds exact IDs in the session CSV and waits for Analyze Credit Risk before scoring.
- `show_manual_entry`: validates a manually entered six-month record.
- `download_template`: offers the required CSV headings without invented account data.
- `read_upload`: displays a clear error when a CSV cannot be read or validated.
- `show_customer_result`: displays probability, review priority, estimated loss, and approximate reasons.
- `show_latest_payment_what_if`: re-scores one copied account with its latest repayment code set to paid on time.
- `show_history`: displays the six source months for an officer to verify.
- `show_portfolio_breakdown`: summarizes uploaded accounts by latest repayment status.
- `show_batch`: reads and validates an uploaded CSV.
- `display_batch_results`: shows a searchable, filtered review queue, selected-row history, and the scored download.
- `save_history_rows`: saves score metadata only in session memory.
- `show_prediction_history`: searches, compares, and exports saved session estimates.
- `assistant_answer` and `show_assistant`: provide reviewed, limited answers about risk and general financial readiness.
- `show_simulator`: recalculates validation costs when assumptions change.
- `show_policy_details`: displays the assumed cost matrix and cost-ratio sensitivity.
- `show_cost_chart`: marks the current, cheapest, and theoretical cutoffs on a plot.

`src/settings.py` contains constants only. The two small test files check the arithmetic and data rules; they do not train the model.

## Deployment

The public educational demonstration is at https://credit-default-risk-api-vivek.onrender.com/. The free Render service may take 30–60 seconds to wake after inactivity. `Dockerfile`, `.dockerignore`, and `render.yaml` exist only to package and deploy the Streamlit app; they contain no model or feature logic. Dependencies in `requirements.txt` are pinned to the versions used for the saved model. The public app has no bank authentication, so use only anonymized demonstration data there.

### Optional MySQL persistence

Create an empty MySQL database named `credit_risk_demo` (or choose another name). Install dependencies, then set these environment variables in the same PowerShell terminal before starting Streamlit:

```powershell
python -m pip install -r requirements.txt
$env:MYSQL_URL = 'mysql+pymysql://app_user:URL_ENCODED_PASSWORD@127.0.0.1:3306/credit_risk_demo'
$env:ACCOUNT_HASH_SECRET = 'replace-with-a-long-random-private-string'
python -m streamlit run app.py
```

For local testing, you can instead create the Git-ignored file `.streamlit/secrets.toml` with the following values. Replace the password with the one that succeeds in a fresh MySQL Workbench login; do not post it in chat or commit this file:

```toml
MYSQL_HOST = "127.0.0.1"
MYSQL_PORT = 3306
MYSQL_USER = "root"
MYSQL_PASSWORD = "your-working-password"
MYSQL_DATABASE = "credit_risk_demo"
ACCOUNT_HASH_SECRET = "replace-with-a-long-random-private-string"
```

Use a dedicated MySQL user with privileges on this database only. URL-encode special characters in its password. Keep both settings out of Git. On startup the app creates `scored_accounts`, `account_inputs`, and `prediction_history`. A successful analysis inserts or updates one output row and its 19 input fields, joined by `account_hash`. Monetary inputs are stored in INR as entered or uploaded; repayment codes keep their original values. The complete uploaded CSV file and raw customer ID are not stored. Clicking **Save result to history** adds a separate historical score entry. The Overview and Prediction history pages read their values from MySQL. To inspect analyzed inputs with their outputs, run `SELECT i.*, s.default_probability, s.review_priority, s.prediction FROM account_inputs AS i JOIN scored_accounts AS s USING (account_hash) ORDER BY i.analyzed_at DESC LIMIT 10;`. Saved history can be checked with `SELECT * FROM prediction_history ORDER BY history_id DESC LIMIT 10;`. The public, unauthenticated demo must only receive anonymized sample data. Local MySQL on a laptop is not reachable from the Render service; the live app needs a separately hosted MySQL database and environment variables configured in Render. Do not expose your laptop's MySQL port to the internet for this demo.

For a FreeDB remote database, set `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE`, and `ACCOUNT_HASH_SECRET` as private Render environment variables. `MYSQL_URL` from FreeDB's **Copy URI** button can replace the five host/port/user/password/database fields. Set `MYSQL_SSL_CA_PEM` to the complete contents of the `ca.pem` certificate downloaded from the FreeDB dashboard. FreeDB's current CA certificate is verified by Python, but its server certificate does not match `sql.freedb.tech`, so set `MYSQL_SSL_VERIFY_HOSTNAME=false` for this host; certificate-chain verification remains enabled. For local testing, set `MYSQL_SSL_CA_FILE` to the absolute path of the downloaded `ca.pem` instead. The FreeDB free database expires 30 days after creation. Export its tables before expiry. Do not put FreeDB credentials or certificate text in Git.

The free Render service can take roughly 30–60 seconds to respond after sleeping. Open it a few minutes before a presentation.
