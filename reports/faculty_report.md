# Faculty report: credit default risk and cost-sensitive review

This report contains measured project evidence. The public employee app shows review priorities, while this report explains the model comparison and evaluation. Source: 30,000 UCI credit-card records (Taiwan, 2005). Stratified splits: 18,000 train, 6,000 validation, 6,000 test. `ID` and demographic fields are excluded from model inputs.

## Validation comparison

All rows below use a **0.50 cutoff** so the comparison is consistent. Costs use the illustrative matrix stated below. The three constant/rule baselines are references, not trained classifiers.

| Candidate | ROC-AUC | Average precision | Accuracy | Precision | Default recall | F1 | Assumed cost (units) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7484 | 0.5023 | 0.8102 | 0.6604 | 0.2916 | 0.4046 | 48,990,000 |
| Decision Tree | 0.7647 | 0.5117 | 0.8157 | 0.6963 | 0.2954 | 0.4148 | 48,460,000 |
| Random Forest | **0.7853** | **0.5582** | **0.8192** | 0.6764 | 0.3497 | **0.4610** | **45,370,000** |
| Flag nobody | 0.5000 | 0.2212 | 0.7788 | 0 | 0 | 0 | 66,350,000 |
| Flag everybody | 0.5000 | 0.2212 | 0.2212 | 0.2212 | 1.0000 | 0.3622 | 46,730,000 |
| Rule: `PAY_1 >= 2` | 0.6361 | 0.3660 | 0.8160 | 0.6831 | 0.3135 | 0.4298 | 47,480,000 |

Exact values are in [model_comparison.csv](model_comparison.csv). The model was selected by validation ROC-AUC, with a 0.01 tolerance favouring simpler Logistic Regression. Random Forest won by more than that tolerance. Ranking each trained model at *its own* cheapest validation cutoff also favoured Random Forest: **32,570,000**, versus **34,540,000** for Logistic Regression and **34,730,000** for Decision Tree. See [model_cost_comparison.csv](model_cost_comparison.csv).

![Validation ROC curves](roc_curves.png)

![Validation precision–recall curves](precision_recall_curves.png)

The precision–recall baseline is the validation default rate, about 22.1%. Random Forest's average precision was 0.5582 on validation; this is a ranking measure, not precision at the selected cutoff.

## Assumed cost matrix and cutoff

| Actual outcome | Not flagged | Flagged |
| --- | ---: | ---: |
| No default | 0 (true negative) | 10,000 (false positive) |
| Default | 50,000 (false negative) | 0 (true positive) |

These are **hypothetical cost units, not bank costs or rupees**. Total assumed cost = `FP × 10,000 + FN × 50,000`. The theoretical break-even cutoff is `10,000 / (10,000 + 50,000) = 0.1667` if probabilities are well calibrated and these are the relevant costs. Sweeping validation cutoffs from 0.01 to 0.99 found **0.15** as the measured minimum. Across 200 seeded resamples of validation rows, the best cutoff had a 5th-to-95th percentile range of **0.13 to 0.19** (median **0.15**). This describes sampling variation, not a guarantee for another population. The [threshold summary](threshold_summary.csv), [threshold table](threshold_table.csv), [cost plot](threshold_cost.png), and [cost-ratio sensitivity plot](cost_sensitivity.png) show the tradeoff.

![Validation threshold cost](threshold_cost.png)

## Held-out test result at cutoff 0.15

| Actual outcome | Not flagged | Flagged |
| --- | ---: | ---: |
| No default | TN = 2,823 | FP = 1,850 |
| Default | FN = 301 | TP = 1,026 |

Default recall was **77.32%**, precision **35.67%**, F1 **0.4882**, ROC-AUC **0.7779**, average precision **0.5582**, and accuracy **64.15%**. Accuracy is lower than the 77.88% majority-class baseline because the cost-based cutoff intentionally flags more accounts to miss fewer defaults. The model still produces many false alarms; this is a decision-support prototype, not an automatic lending decision.

| Test comparison | Assumed cost (units) | Estimated saving at 0.15 |
| --- | ---: | ---: |
| Cost-based cutoff 0.15 | 33,550,000 | — |
| Standard cutoff 0.50 | 45,220,000 | 11,670,000 |
| Flag nobody | 66,350,000 | 32,800,000 |
| Flag everybody | 46,730,000 | 13,180,000 |

These savings are **estimates under the assumed matrix**, not measured financial returns. The held-out test set was used only after the model and cutoff were chosen on validation data.

## Probability quality and explanations

The selected model's validation Brier score was **0.1341** and test Brier score **0.1352**. The ten-group [calibration plot](calibration.png) is a diagnostic; it does not prove perfect calibration or validity for another bank. No calibration transformation was added.

The app predicts with the saved Random Forest. Its plain-language points to check use [SHAP TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html) on that same model. For a checked account, the SHAP baseline plus the feature contributions matched the saved probability in a local verification. The points are model attributions, **not causes or a bank's official lending reasons**. Using Logistic Regression as the final predictor would have raised minimum *validation* cost by about **6.0%** under the assumed costs; this was not a test-set selection decision.

## Scope and viva limits

- The employee interface uses plain HTML, CSS, and JavaScript with a FastAPI backend. The historical repository name still says `api`, and FastAPI endpoints are documented at `/docs`.
- The demo can persist anonymized analyzed inputs and results to MySQL. It has no authentication, authorized bank feed, or real customer queue; only anonymized teaching records should be used.
- The dataset is Taiwan credit-card data from 2005; amounts are in TWD. It does not validate an Indian bank's customers or lending policy.
- Excluding demographic columns avoids direct use of them, but does **not** prove fairness. Group fairness and drift monitoring are not implemented.
- `Dockerfile`, `.dockerignore`, and `render.yaml` package and deploy the app; they do not contain model logic. `requirements.txt` pins the versions used for the saved model.
- The test suite covers costs, data rules, splits, and practice CSV scoring. Run `python -m pytest -q` from the project environment.
