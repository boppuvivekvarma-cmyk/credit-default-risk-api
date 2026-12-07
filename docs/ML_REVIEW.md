# ML review guide: Credit Default Risk Prediction

Use this for the faculty presentation. All numerical results below come from the saved `models/credit_risk.joblib` and generated reports. The costs are **illustrative cost units**, not bank charges or INR.

## One-minute explanation

Our project estimates whether a credit-card account will default **next month** from its credit limit and six months of repayment statuses, bills, and payments. We trained Logistic Regression, Decision Tree, and Random Forest on the UCI Default of Credit Card Clients data. Random Forest performed best on validation ranking and under our assumed error costs. We saved that one predictor and chose a **0.15** review cutoff using validation data. The app reports a probability and a review priority; a bank officer still makes any lending decision.

## Data and model workflow

```mermaid
flowchart LR
    A[UCI records: 30,000] --> B[Validate 19 inputs]
    B --> C[Stratified split: 18,000 train / 6,000 validation / 6,000 test]
    C --> D[Fit three pipelines on train only]
    D --> E[Compare models and choose cutoff on validation]
    E --> F[Evaluate once on untouched test]
    F --> G[Save Random Forest pipeline and metadata]
```

Each pipeline creates four behavioural features, fits a scaler, then fits a classifier. The scaler learns from the **training split only**. The test split is used after model and cutoff selection. The saved pipeline applies the same steps to API inputs.

## Questions and short answers

**1. Why is this a classification problem?**  
The target is a category: default next month (`1`) or no default (`0`). The classifier also gives a probability, which we use to set a review threshold.

**2. Which algorithm is actually used in the live app?**  
One **Random Forest classifier** in `models/credit_risk.joblib`. The other classifiers are comparison candidates, not additional live predictors.

**3. Which models did we compare, and why not keep all three?**  
We compared Logistic Regression, Decision Tree, and Random Forest under the same validation split. Keeping one final predictor makes inference and explanation consistent. Random Forest had the best validation ROC-AUC (**0.7853**), PR-AUC (**0.5582**), and lowest model-specific validation cost (**32,570,000** units).

**4. Why not Logistic Regression?**  
It is simpler, but its validation ROC-AUC was **0.7484**, more than 0.01 below Random Forest, and its minimum assumed validation cost was **34,540,000** units. The selection rule would prefer Logistic Regression only if its ROC-AUC were within 0.01 of the best.

**5. Why not a single Decision Tree?**  
It was competitive but weaker: validation ROC-AUC **0.7647**, PR-AUC **0.5117**, and minimum validation cost **34,730,000** units. A forest averages many trees and performed better here.

**6. Why did we not use SVM or XGBoost?**  
The final implementation compares three sufficient, explainable candidate families. The measured selection is limited to those three; we make no claim that untested algorithms would perform worse. This is a scope choice, not a scientific conclusion about every classifier.

**7. What exactly are the model inputs?**  
**19 supplied fields:** `LIMIT_BAL` (credit limit), `PAY_1`–`PAY_6` (repayment codes), `BILL_AMT1`–`BILL_AMT6` (statement bills), and `PAY_AMT1`–`PAY_AMT6` (payments). Month 1 is most recent. The UCI training records are historical Taiwanese credit-card data.

**8. What features does the pipeline calculate?**  
Four summaries: average bill-to-limit ratio (`avg_utilization`), maximum repayment-delay code (`max_delay`), number of delayed months (`months_delayed`), and total payment-to-bill ratio (`avg_payment_ratio`). The pipeline therefore uses **23 features after engineering**. These come only from the six supplied months and credit limit.

**9. Is Customer ID a prediction feature?**  
No. It is only for exact CSV search and deduplication. `ID`, `SEX`, `AGE`, `MARRIAGE`, and `EDUCATION` are excluded from the model input schema. Excluding demographic columns does **not** prove the model is fair.

**10. How are invalid or missing inputs handled?**  
The app rejects blank, nonnumeric, nonfinite, and out-of-range model values before scoring. Repayment codes must be integers from `-2` to `8`. The manual form uses simpler labels while preserving the underlying codes.

**11. What is data leakage, and how did we avoid it?**  
Leakage means training uses information it could not have at prediction time or learns from validation/test records. Our engineered features use only the recorded history. The feature/scaler/classifier pipeline fits on training rows; validation chooses the model and cutoff; test is held back until final evaluation.

**12. Why not choose by accuracy alone?**  
About **22.1%** of accounts defaulted. Flagging nobody can score about **77.9% accuracy** while catching **zero defaults**. Our problem values missed defaults more heavily, so recall and assumed cost matter.

**13. Why is test accuracy only 64.15% at the selected cutoff?**  
At **0.15**, the model flags more accounts. It catches **77.32% of defaults**, but creates more false alarms. That is an explicit tradeoff under the hypothetical cost matrix, not a claim that 64.15% is universally good.

**14. What do precision, recall, ROC-AUC, and PR-AUC mean here?**  
- **Precision:** among flagged accounts, the fraction that really defaulted. Test: **35.67%** at 0.15.
- **Recall:** among actual defaults, the fraction flagged. Test: **77.32%** at 0.15.
- **ROC-AUC:** how well probabilities rank defaults above non-defaults across thresholds. Test: **0.7779**.
- **PR-AUC / average precision:** summarizes precision-versus-recall ranking, useful when defaults are less common. Test: **0.5582**. This is **not** precision at 0.15.

**15. What is the explicit cost matrix?**  
True positive and true negative cost **0**; false positive cost **10,000**; false negative cost **50,000**. Total assumed cost is `FP × 10,000 + FN × 50,000`. A missed default is assumed five times as costly as a false alarm.

**16. How was the 0.15 threshold selected?**  
We evaluated thresholds **0.01 to 0.99** on validation probabilities and selected the lowest-cost threshold. The theoretical break-even value is `10,000 / (10,000 + 50,000) = 0.1667` if probabilities are well calibrated. The measured validation minimum was **0.15**. A 200-resample bootstrap produced a 5th–95th percentile range of **0.13–0.19**.

**17. What happened on the untouched test set?**  
At 0.15: **TP 1,026; TN 2,823; FP 1,850; FN 301**. Assumed cost was **33,550,000** units, versus **45,220,000** at threshold 0.50. The difference, **11,670,000 units**, is an estimate under our chosen costs, not actual bank savings.

**18. Are the probabilities calibrated?**  
We checked calibration with a ten-bin plot and Brier score (**0.1341 validation; 0.1352 test**). We did **not** fit a separate calibration transformation. The check does not establish perfect calibration or validity for another population.

**19. How are individual reasons generated?**  
SHAP TreeExplainer uses the **same saved Random Forest** that predicts. It highlights model features that pushed the estimate up or down relative to a baseline. They are attributions, not proof of a causal reason for default or an official bank reason code.

**20. What are the main limitations?**  
The dataset is historical Taiwan credit-card data, not validated Indian bank data. INR figures are approximate conversions for the demo. Cost values are hypothetical. We have no real bank integration, verified exposure balances, fairness certification, or authorization to use real customer records.

## Where to point in the code

| Question | File and function |
| --- | --- |
| Input validation and train/validation/test split | `src/data_prep.py`: `clean_data`, `check_values`, `split_data` |
| The 19 inputs and four added features | `src/data_prep.py`: `MODEL_COLUMNS`; `src/features.py`: `add_features` |
| Three candidate algorithms | `src/train.py`: `candidates` |
| Pipeline and leakage control | `src/train.py`: `make_pipeline` |
| Model comparison and selection | `src/train.py`: `compare_models`, `choose_model` |
| Threshold and business cost | `src/cost.py`: `threshold_table`, `best_threshold`, `total_cost` |
| Saved model and test result | `src/train.py`: `main`, `test_summary`, `save_selected_model` |
| Individual model attributions | `src/reasons.py`: `explain_customer` |

**Evidence to open in the presentation:** `reports/model_comparison.csv`, `reports/model_cost_comparison.csv`, `reports/precision_recall_curves.png`, `reports/calibration.png`, `reports/threshold_cost.png`, and `reports/threshold_summary.csv`. The companion `reports/faculty_report.md` has the detailed evaluation tables.
