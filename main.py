"""Inference API for the two saved credit-default models.

The three-month model supports the original cost-sensitive project study.
The six-month model supports predictions from bills and payments only.
"""
from pathlib import Path
import json
import math
import sqlite3

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from train_model import RAW, SIX_RAW, evaluate, optimize_threshold

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / 'model.pkl'
SIX_MODEL_PATH = ROOT / 'model_6month.pkl'
HISTORICAL_DB = ROOT / 'six_month_records.sqlite3'

if not MODEL_PATH.is_file() or not SIX_MODEL_PATH.is_file():
    raise RuntimeError('Saved models are missing. Run train_model.py and train_model.py --six-month.')
ARTIFACT = joblib.load(MODEL_PATH)
SIX_ARTIFACT = joblib.load(SIX_MODEL_PATH)
app = FastAPI(title='Credit Default Risk Prediction with Cost-Sensitive Decisions',
              telemetry={'tracing': False, 'metrics': False, 'logs': False})


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    features: dict[str, float]


class CostRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    false_positive_cost: float = Field(default=2000, gt=0, le=100000000)
    false_negative_cost: float = Field(default=20000, gt=0, le=100000000)


def validate_features(features: dict[str, float], schema: list[str], six_month: bool) -> pd.DataFrame:
    missing = set(schema) - set(features)
    unexpected = set(features) - set(schema)
    if missing or unexpected:
        raise HTTPException(422, detail={'missing': sorted(missing), 'unexpected': sorted(unexpected)})
    if any(not math.isfinite(value) for value in features.values()):
        raise HTTPException(422, detail='All feature values must be finite')
    if not 0 < features['LIMIT_BAL'] <= 1000000000:
        raise HTTPException(422, detail='Credit limit must be positive and at most one billion')
    count = 6 if six_month else 3
    if any(features[f'PAY_AMT{i}'] < 0 or features[f'PAY_AMT{i}'] > 1000000000
           or abs(features[f'BILL_AMT{i}']) > 1000000000 for i in range(1, count + 1)):
        raise HTTPException(422, detail='Bill or payment amount is outside the accepted range')
    if not six_month and any(features[f'PAY_{i}'] not in range(-2, 9) for i in (0, 2, 3)):
        raise HTTPException(422, detail='Invalid repayment status')
    return pd.DataFrame([{name: features[name] for name in schema}])


def score(features: dict[str, float], artifact: dict, schema: list[str], six_month: bool) -> dict:
    row = validate_features(features, schema, six_month)
    probability = float(artifact['pipeline'].predict_proba(row)[0, 1])
    threshold = float(artifact['threshold'])
    return {
        'default_probability': probability,
        'predicted_class': int(probability >= threshold),
        'decision': 'flag_for_review' if probability >= threshold else 'no_flag',
        'decision_threshold': threshold,
        'model_name': artifact['model_name'],
        'model_version': artifact.get('model_version'),
        'note': 'Historical educational estimate, not a credit score or lending decision.',
    }


@app.get('/')
def root():
    return {'service': 'Credit default risk ML API', 'status': 'running', 'documentation': '/docs'}


@app.get('/health')
def health():
    return {'status': 'ok', 'models_loaded': ['three_month', 'six_month']}


@app.post('/predict')
def predict(request: PredictionRequest):
    return score(request.features, ARTIFACT, RAW, False)


@app.post('/six-month/predict')
def six_month_predict(request: PredictionRequest):
    result = score(request.features, SIX_ARTIFACT, SIX_RAW, True)
    return {'source': 'entered_six_month_details', 'estimated_default_probability': result['default_probability'],
            **result}


@app.get('/six-month/by-id/{dataset_id}')
def six_month_by_id(dataset_id: int):
    if not 1 <= dataset_id <= 30000:
        raise HTTPException(422, detail='Dataset ID must be between 1 and 30000')
    if not HISTORICAL_DB.is_file():
        raise HTTPException(503, detail='Historical record database is unavailable')
    with sqlite3.connect(f'file:{HISTORICAL_DB.as_posix()}?mode=ro', uri=True) as connection:
        row = connection.execute('SELECT features_json FROM historical_records WHERE dataset_id = ?',
                                 (dataset_id,)).fetchone()
    if row is None:
        raise HTTPException(404, detail='Dataset ID not found')
    features = json.loads(row[0])
    result = score(features, SIX_ARTIFACT, SIX_RAW, True)
    return {'source': 'historical_uci_record', 'dataset_id': dataset_id, 'features': features,
            'estimated_default_probability': result['default_probability'], **result}


@app.get('/model-info')
def model_info():
    keys = ('model_name', 'threshold', 'fp_cost', 'fn_cost', 'feature_names', 'engineered_features',
            'validation_metrics', 'validation_at_050', 'test_metrics', 'test_at_050',
            'baseline_validation_metrics', 'model_comparison', 'split_sizes', 'calibration_audit')
    return {key: ARTIFACT[key] for key in keys}


@app.get('/six-month/model-info')
def six_month_model_info():
    keys = ('model_name', 'model_version', 'feature_names', 'engineered_features', 'threshold',
            'validation_metrics', 'test_metrics', 'test_at_050', 'test_calibration',
            'model_comparison', 'split_sizes')
    return {key: SIX_ARTIFACT[key] for key in keys}


def threshold_result(artifact: dict, costs: CostRequest) -> dict:
    labels = artifact['validation_labels']
    probabilities = artifact['validation_probabilities']
    fp, fn = costs.false_positive_cost, costs.false_negative_cost
    threshold = optimize_threshold(labels, probabilities, fp, fn)
    optimal = evaluate(labels, probabilities, threshold, fp, fn)
    standard = evaluate(labels, probabilities, .5, fp, fn)
    return {'optimal_threshold': threshold,
            'cost_matrix': {'true_negative': 0, 'false_positive': fp,
                            'false_negative': fn, 'true_positive': 0},
            'optimized_validation': optimal, 'standard_050_validation': standard,
            'estimated_cost_reduction': standard['business_cost'] - optimal['business_cost'],
            'note': 'Illustrative costs and validation estimates. Saved prediction thresholds do not change.'}


@app.post('/optimize-threshold')
def optimize(costs: CostRequest):
    return threshold_result(ARTIFACT, costs)


@app.get('/threshold-sweep')
def threshold_sweep():
    return {'split': 'validation', 'selected_threshold': ARTIFACT['threshold'],
            'rows': ARTIFACT['threshold_sweep']}
