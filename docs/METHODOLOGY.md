# Methodology

## Question and source

Predict `default payment next month` (1 = default, 0 = no default) from the [UCI Default of Credit Card Clients dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients). The source contains 30,000 historical Taiwan credit-card records, with 6,636 defaults (22.12%). Yeh donated the dataset to UCI in 2016; UCI lists it under CC BY 4.0. Credit-limit, bill, and payment amounts in the source are NT dollars. The project's *cost units* below are hypothetical and are not NT dollars or measured bank losses.

## Inputs and splits

The original IDs are unique and excluded from prediction. Ten raw features are used: credit limit, the most recent three repayment statuses, three bill amounts, and three payment amounts. Eight deterministic behavioural features are computed from those inside the pipeline. Three months were chosen to support a short historical-record demonstration without manual customer entry. This is a scope choice: the workbook has six months, and the earlier 19-input study in the README showed a slightly higher validation PR-AUC. Sex, age, marriage, and education are excluded from model inputs.

Two stratified splits with seed 42 give 18,000 training, 6,000 validation, and 6,000 test rows. Source IDs are unique, so ID grouping is unnecessary. The 56 repeated full feature patterns without ID are not automatically duplicates of the same person. No target or post-outcome variable is used as a feature. Data cleaning, feature construction, median imputation, and scaling are inside the sklearn pipeline, fitted only on training folds. Invalid limits, repayment codes, and negative payments are treated as missing; negative bills can represent credit balances and are retained.

## Models, imbalance, and uncertainty

Logistic Regression, SVM, Decision Tree, Random Forest, and Gradient Boosting use the same splits. Each has a two-candidate `GridSearchCV` with the same three-fold stratified training CV and PR-AUC selection. The candidates are logistic and SVM `C=[0.5,1]`, tree depth `[5,6]`, forest minimum leaf size `[15,25]`, and boosting trees `[120,140]`. SVM uses a linear support-vector classifier with sigmoid probability calibration inside each training fold. All preprocessing and calibration are fitted within training folds. The final model is selected by minimum validation business cost, with PR-AUC as a tie-breaker. No resampling or class weights are applied. To address imbalance in evaluation, the project emphasizes default recall, PR-AUC, and the assumed cost rather than overall accuracy.

The [repayment-history precision–recall plot](precision_recall.png) and [six-month precision–recall plot](six_month_precision_recall.png) use measured validation probabilities from all five candidates. A separate `/research` page presents these plots, the model comparison, threshold-versus-cost chart, explicit cost matrix, and decision rule for faculty evaluation. The customer page omits those technical details.

For each model, 500 paired stratified bootstrap resamples of the validation predictions produce percentile 95% intervals for PR-AUC and ROC-AUC. Gradient Boosting's validation PR-AUC is 0.5513 (95% bootstrap interval 0.530–0.578); Random Forest's is 0.5537 (0.530–0.581). The paired interval for their PR-AUC difference is -0.010 to 0.006, crossing zero. This does not establish that either ranks defaults better. Gradient Boosting is selected because its **validation cost under the stated assumptions** is lower (8,522,000 versus 8,574,000). This small cost difference may not persist in new data. Bootstrap intervals describe sampling uncertainty on this historical validation set; they do not establish generalization to another country or time.

## Probability quality

The selected model is not recalibrated. Its held-out test Brier score is 0.1356, compared with 0.1723 for predicting the training default rate for everyone; ten-band expected calibration error is 0.0065. Validation and test reliability bins are saved and exposed by `/api/calibration`. These are favourable *historical-split* checks, but predicted percentages are still estimates, not verified probabilities for today's customers. No before/after calibration claim is made because no calibration fit was performed. Calibration would need fresh data before any actual bank use.

## Costs and decision rule

The assignment's illustrative matrix is:

| Actual outcome | No review flag | Review flag |
| --- | ---: | ---: |
| No default | TN = 0 | FP = 2,000 |
| Default | FN = 20,000 | TP = 0 |

A missed default may involve unpaid exposure; a false alarm may cause unnecessary review or lost goodwill. The 10:1 ratio and absolute units are *assumptions*, not bank financial data. Total cost is `2,000 × FP + 20,000 × FN`. The training run evaluates thresholds 0.00 through 1.00 at 0.01 intervals on validation predictions, choosing the lowest-cost threshold (ties favour the higher threshold). For calibrated probabilities, the theoretical Bayes threshold for these costs is `C_fp/(C_fp+C_fn) = 9.09%`. The empirical validation optimum is **9%**. The difference can reflect the grid, sampling, or calibration error.

On validation data, Gradient Boosting's chosen rule has FP=3,251, FN=101, cost=8,522,000 (1,420.3 units per record). Flag nobody costs 26,540,000; flag everybody 9,346,000; a 0.50 threshold 17,940,000. Estimated validation savings versus those policies are 18,018,000 (67.9%), 824,000 (8.8%), and 9,418,000 (52.5%) respectively. These are *assumption-dependent validation estimates*. The site allows changing costs without modifying the deployed default rule and shows sensitivity across FN:FP ratios 1:1 through 20:1.

The selected threshold is frozen for the final untouched test evaluation. Test confusion matrix, with rows actual no-default/default and columns no-flag/flag, is `[[1372, 3301], [90, 1237]]`. Test cost under the same assumptions is 8,402,000, default recall 93.2%, precision 27.3%, and accuracy 43.5%. The low accuracy reflects the intentionally recall-heavy cost rule, not a target to inflate. At 0.50, test accuracy is higher but more defaults are missed. No threshold or model was selected using test cost.

## Group check and importance

After model selection, the test rows are joined to historical sex, age, and education codes solely for aggregate auditing. The API reports group counts, recall, false-positive rates, and flag rates. These differences are descriptive; old categorical codes and unequal group sizes limit interpretation. They do not prove fairness.

Grouped permutation on validation data measures the drop in PR-AUC when repayment status, bills, payments, or credit limit are shuffled. Repayment status has the largest drop. This is global model reliance, not a causal or individual explanation. SHAP and local explanations are not included in this lightweight deployment.

## Reproducibility and limits

Run `python train_model.py` with the original workbook at the project root to regenerate `model.pkl`, `model_metadata.json`, and `demo_profiles.sqlite3`. The packaged demo database contains the three hand-picked validation examples and 6,000 held-out test *input* rows assigned new anonymous IDs after evaluation. It contains no outcomes. Predictions are computed live from the saved pipeline.

### Six-month two-option extension

Run `python train_model.py --six-month` to create `model_6month.pkl`, `model_6month_metadata.json`, and `six_month_records.sqlite3`. This model uses the credit limit plus six bill and six payment amounts (13 raw inputs) and six deterministic behavioural features. Repayment-status codes are deliberately excluded because they cannot be reliably reconstructed from bill and payment totals. Preprocessing is fitted only on training folds, with the same seed-42 stratified 18,000/6,000/6,000 split, five classifiers including SVM, two-candidate three-fold training search, validation cost selection, and frozen final test evaluation. It uses the same illustrative 2,000/20,000 costs.

Random Forest was selected at a validation threshold of **11%**. Validation PR-AUC is 0.4553 and assumed cost is 8,750,000. Held-out test PR-AUC is 0.4591; confusion matrix is `[[1216, 3457], [88, 1239]]`, default recall 93.4%, and assumed cost 8,674,000. Test Brier score is 0.1495 and ten-bin calibration gap is 0.0169. This is weaker ranking than the earlier three-month model with repayment statuses (test PR-AUC 0.5471), despite using a longer bill/payment history. The result illustrates how important the missing status codes are; it must not be described as an improvement.

The read-only six-month database contains the 13 input values for every original UCI ID (1–30,000), with no outcome labels or demographic fields. IDs retrieve rows but never enter the model. Some lookup rows were in the training split, so their displayed predictions are demonstrations, **not** independent performance evidence; the held-out test metrics above are the evaluation evidence. A manual request uses the same 13-value schema and pipeline. The API scores it without saving the submitted amounts. The model was trained on historical NT-dollar data, so current customer amounts from another country or currency are outside its validated setting. It cannot produce an official credit score or support a real lending decision.

The data are old and from one market. Assumed costs and a validation-selected threshold may not hold for current accounts. The public app has no authorized customer data, cannot provide a visitor's own risk, and must not be used to approve or decline credit. Real use would require current data, consent and access controls, security review, updated calibration and fairness analysis, and human decision governance.
