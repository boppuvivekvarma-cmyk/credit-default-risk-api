# ClearPath pre-upgrade audit (2 December 2026)

This records the state found before the upgrades described in `METHODOLOGY.md`. It is not the current scorecard.

## Data and split

- Source: UCI Default of Credit Card Clients workbook, 30,000 rows and 25 columns, loaded with `header=1`. Target: `default payment next month`; 6,636 defaults (22.12%) and 23,364 non-defaults.
- All 30,000 source IDs are unique; no duplicate full rows including ID. There are 56 repeated combinations of the 23 non-ID, non-target fields. Those may be distinct customers and are not silently deleted. The ID is excluded from the model. There are no missing workbook cells; the pipeline still handles invalid values and missing inputs.
- Seed 42, two stratified splits produce 18,000 train, 6,000 validation, and 6,000 test rows. Unique source IDs make grouping by ID unnecessary. Training indices and held-out indices are disjoint. The test set is used once after model and threshold selection for final evaluation and audits.

## Inputs and fitting

- Ten raw predictors: `LIMIT_BAL`, repayment statuses `PAY_0`, `PAY_2`, `PAY_3`, bills `BILL_AMT1`–`BILL_AMT3`, payments `PAY_AMT1`–`PAY_AMT3`. Eight behavioural features are computed from these. Only the three most recent months are used to keep the public demonstration concise; the original workbook has six months. This is a deliberate scope choice, with a measured performance tradeoff documented in the README.
- Sex, age, marital status, and education are excluded from prediction. Sex, age, and education are read from the held-out test rows only for descriptive group auditing.
- Feature construction, invalid-value handling, imputation, and scaling are inside the sklearn pipeline. Fitted preprocessing statistics come from training folds only. No class weights, SMOTE, or undersampling are used; imbalance is addressed by PR-AUC, default recall, and cost-based threshold selection rather than by altering the class distribution.

## Model evaluation and threshold

- Four classifiers: Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting. Each has 3-fold stratified training cross-validation PR-AUC. Hyperparameters are fixed in code; there is no search. All four are measured on the same validation split and the final model is selected by minimum validation cost, with PR-AUC as a tie-breaker.
- Per-model validation metrics: accuracy, precision, default recall, F1, ROC-AUC, PR-AUC, Brier score, confusion matrix, FP, FN, and assumed total cost. The final model also has untouched test metrics. The majority-class baseline flags nobody.
- Illustrative costs: TN=0, TP=0, FP=2,000, FN=20,000 cost units. This 10:1 ratio follows the original project requirement; it is an assumption, not a bank estimate. The selected validation threshold is the lowest-cost cutoff among every distinct predicted probability plus 0 and 1. The saved threshold is then frozen for test evaluation. The API can recompute a different threshold from saved validation labels and predictions without retraining.
- The final model is Gradient Boosting, threshold 0.0851719378. Validation PR-AUC is 0.5510874 and cost is 8,484,000. Test PR-AUC is 0.5478, confusion matrix `[[1271, 3402], [80, 1247]]`, and cost is 8,404,000. Accuracy at this deliberately recall-heavy rule is about 42%.
- Test Brier score and a ten-bin calibration gap are measured. There is no calibration adjustment. These percentages should be understood as estimates on an old historical dataset, not verified personal probabilities today.

## Existing API and presentation

- Routes: `/`, `/health`, `/demo-profiles`, `/demo-profiles/{profile_id}`, `/demo-records/random`, `/demo-records/{sample_id}`, `/model-info`, `/predict`, `/assessment`, and `/optimize-threshold`; FastAPI serves `/docs`.
- The public page leads with a sample browser. Model comparison and cost analysis are inside an expandable section. This hides the official cost-sensitive deliverable from the first screen.
- The three curated examples are validation records selected for illustrative patterns. The 6,000 random/ID examples are held-out test input rows packaged after final evaluation. Their outcomes and original IDs are not exposed. These are historical examples, never a visitor's account.
