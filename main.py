"""FastAPI inference from the locally trained model.pkl."""
from pathlib import Path
import math
import json
import os
import sqlite3
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from uuid import uuid4
from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from train_model import RAW, SIX_RAW, optimize_threshold, evaluate

MODEL_PATH = Path(__file__).resolve().parent / 'model.pkl'
if not MODEL_PATH.is_file():
    raise RuntimeError('model.pkl is missing; run python train_model.py before starting the API')
ARTIFACT = joblib.load(MODEL_PATH)
if 'pipeline' not in ARTIFACT or 'threshold' not in ARTIFACT:
    raise RuntimeError('model.pkl is missing the trained pipeline or threshold; run train_model.py')
app = FastAPI(title='Credit Default Risk Prediction with Cost-Sensitive Decisions')
SIX_MODEL_PATH = Path(__file__).resolve().parent / 'model_6month.pkl'
if not SIX_MODEL_PATH.is_file():
    raise RuntimeError('model_6month.pkl is missing; run python train_model.py --six-month')
SIX_ARTIFACT = joblib.load(SIX_MODEL_PATH)
PREDICT_CALLS = defaultdict(deque)
COMPLAINT_CALLS = defaultdict(deque)
FRONTEND = Path(__file__).resolve().parent / 'frontend'
app.mount('/static', StaticFiles(directory=FRONTEND), name='static')
DATABASE_URL = os.getenv('DATABASE_URL', '').strip()
LOCAL_DATABASE = Path(__file__).resolve().parent / 'assessments.sqlite3'
DEMO_DATABASE = Path(__file__).resolve().parent / 'demo_profiles.sqlite3'
SIX_DATABASE = Path(__file__).resolve().parent / 'six_month_records.sqlite3'
PERSISTENT_STORAGE = bool(DATABASE_URL)

def database_connection():
    if DATABASE_URL:
        import psycopg
        return psycopg.connect(DATABASE_URL)
    return sqlite3.connect(LOCAL_DATABASE)

def prepare_database():
    with database_connection() as connection:
        connection.execute('''CREATE TABLE IF NOT EXISTS assessment_summary (
            id TEXT PRIMARY KEY, created_at TEXT NOT NULL, model_name TEXT NOT NULL,
            probability REAL NOT NULL, threshold REAL NOT NULL, review_flag INTEGER NOT NULL
        )''')
        connection.execute('''CREATE TABLE IF NOT EXISTS complaints (
            id TEXT PRIMARY KEY, created_at TEXT NOT NULL, issue_type TEXT NOT NULL,
            description TEXT NOT NULL, status TEXT NOT NULL
        )''')

@app.on_event('startup')
def start_database():
    if DATABASE_URL or not os.getenv('RENDER'):
        prepare_database()

@app.get('/', include_in_schema=False)
def home():
    return FileResponse(FRONTEND / 'index.html')

@app.get('/research', include_in_schema=False)
def faculty_research():
    """Separate faculty evidence view; the customer landing page stays simple."""
    return FileResponse(FRONTEND / 'index.html')

@app.get('/research/pr-curves/{view}', include_in_schema=False)
def precision_recall_figure(view: str):
    images = {'repayment': 'precision_recall.png', 'six-month': 'six_month_precision_recall.png'}
    if view not in images:
        raise HTTPException(404, detail='Chart not found')
    return FileResponse(Path(__file__).resolve().parent / 'docs' / images[view], media_type='image/png')

@app.get('/methodology', include_in_schema=False)
def methodology_file():
    return FileResponse(Path(__file__).resolve().parent / 'docs' / 'METHODOLOGY.md',
                        media_type='text/markdown', filename='METHODOLOGY.md')

class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    features: dict[str, float] = Field(json_schema_extra={'example': {
        'LIMIT_BAL': 20000, 'PAY_0': 2, 'PAY_2': 2, 'PAY_3': -1,
        'BILL_AMT1': 3913, 'BILL_AMT2': 3102, 'BILL_AMT3': 689,
        'PAY_AMT1': 0, 'PAY_AMT2': 689, 'PAY_AMT3': 0}})

class CostRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    false_positive_cost: float = Field(default=2000, gt=0, le=100000000)
    false_negative_cost: float = Field(default=20000, gt=0, le=100000000)

class ComplaintRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    issue_type: Literal['incorrect_record', 'result_unclear', 'entry_problem',
                        'summary_problem', 'site_problem', 'other']
    description: str = Field(min_length=15, max_length=1000)

    @field_validator('description', mode='before')
    @classmethod
    def strip_description(cls, value):
        return value.strip() if isinstance(value, str) else value

@app.post('/complaints', status_code=201)
def submit_complaint(complaint: ComplaintRequest, http_request: Request):
    if not DATABASE_URL and os.getenv('RENDER'):
        raise HTTPException(503, detail='Complaint storage is not configured. Please try later.')
    client = http_request.client.host if http_request.client else 'unknown'
    calls = COMPLAINT_CALLS[client]
    now = time.monotonic()
    while calls and calls[0] < now - 3600:
        calls.popleft()
    if len(calls) >= 5:
        raise HTTPException(429, detail='Too many submissions. Please try again later.')
    reference = 'CP-' + uuid4().hex[:10].upper()
    try:
        prepare_database()
        with database_connection() as connection:
            placeholders = ', '.join(['%s' if DATABASE_URL else '?'] * 5)
            connection.execute(
                f'''INSERT INTO complaints (id, created_at, issue_type, description, status)
                    VALUES ({placeholders})''',
                (reference, datetime.now(timezone.utc).isoformat(),
                 complaint.issue_type, complaint.description, 'received'))
    except Exception:
        raise HTTPException(503, detail='Complaint could not be saved. Please try again.')
    calls.append(now)
    return {'reference': reference, 'status': 'received',
            'note': 'This project demonstration records app feedback; it is not a bank support channel.'}

class SixMonthRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    features: dict[str, float]

def six_month_score(features):
    missing = set(SIX_RAW) - set(features)
    extra = set(features) - set(SIX_RAW)
    if missing or extra:
        raise HTTPException(422, detail={'missing': sorted(missing), 'unexpected': sorted(extra)})
    if not all(math.isfinite(value) for value in features.values()):
        raise HTTPException(422, detail='All values must be finite')
    if features['LIMIT_BAL'] <= 0 or features['LIMIT_BAL'] > 1000000000:
        raise HTTPException(422, detail='Credit limit must be positive and at most one billion')
    if any(features[f'PAY_AMT{i}'] < 0 for i in range(1, 7)):
        raise HTTPException(422, detail='Payment amounts cannot be negative')
    if any(abs(features[f'BILL_AMT{i}']) > 1000000000 or features[f'PAY_AMT{i}'] > 1000000000
           for i in range(1, 7)):
        raise HTTPException(422, detail='Amounts must be within one billion')
    row = pd.DataFrame([{column: features[column] for column in SIX_RAW}])
    probability = float(SIX_ARTIFACT['pipeline'].predict_proba(row)[0, 1])
    flagged = probability >= SIX_ARTIFACT['threshold']
    return {'estimated_default_probability': probability, 'decision_threshold': SIX_ARTIFACT['threshold'],
            'decision': 'flag_for_review' if flagged else 'no_flag',
            'model_name': SIX_ARTIFACT['model_name'], 'model_version': SIX_ARTIFACT['model_version'],
            'note': 'Educational estimate from historical Taiwan data; not a credit score or lending decision'}

@app.get('/six-month/model-info')
def six_month_model_info():
    return {key: SIX_ARTIFACT[key] for key in ('model_name', 'model_version', 'feature_names',
            'engineered_features', 'threshold', 'validation_metrics', 'test_metrics',
            'test_at_050', 'test_calibration', 'model_comparison', 'split_sizes')}

@app.post('/six-month/predict')
def six_month_predict(request: SixMonthRequest):
    return {'source': 'entered_six_month_details', **six_month_score(request.features)}

@app.get('/six-month/by-id/{dataset_id}')
def six_month_by_id(dataset_id: int):
    if dataset_id < 1 or dataset_id > 30000:
        raise HTTPException(422, detail='Dataset ID must be between 1 and 30000')
    if not SIX_DATABASE.is_file():
        raise HTTPException(503, detail='Historical record database is unavailable')
    with sqlite3.connect(f'file:{SIX_DATABASE.as_posix()}?mode=ro', uri=True) as connection:
        row = connection.execute('SELECT features_json FROM historical_records WHERE dataset_id = ?',
                                 (dataset_id,)).fetchone()
    if row is None:
        raise HTTPException(404, detail='Dataset ID not found')
    features = json.loads(row[0])
    return {'source': 'historical_uci_record', 'dataset_id': dataset_id,
            'features': features, **six_month_score(features)}

def score(features):
    missing=set(RAW)-set(features)
    extra=set(features)-set(RAW)
    if missing or extra:
        raise HTTPException(422,detail={'missing':sorted(missing),'unexpected':sorted(extra)})
    if not all(math.isfinite(v) for v in features.values()):
        raise HTTPException(422,detail='All values must be finite')
    if features['LIMIT_BAL'] <= 0:
        raise HTTPException(422,detail='Credit limit must be positive')
    if any(features[f'PAY_AMT{i}'] < 0 for i in range(1,4)) or any(features[f'PAY_{i}'] not in range(-2,9) for i in (0,2,3)):
        raise HTTPException(422,detail='Invalid payment amount or repayment status')
    row=pd.DataFrame([{c:features[c] for c in RAW}])
    return float(ARTIFACT['pipeline'].predict_proba(row)[0,1])

@app.get('/health')
def health(): return {'status':'ok','model_loaded':True}

def demo_connection():
    if not DEMO_DATABASE.is_file():
        raise HTTPException(503, detail='Demo profiles are unavailable')
    connection = sqlite3.connect(f'file:{DEMO_DATABASE.as_posix()}?mode=ro', uri=True)
    connection.row_factory = sqlite3.Row
    return connection

@app.get('/demo-profiles')
def demo_profiles():
    with demo_connection() as connection:
        rows = connection.execute('SELECT profile_id, title, summary FROM demo_profiles ORDER BY display_order').fetchall()
    return {'source': 'Anonymized historical examples from the UCI credit-card dataset',
            'profiles': [dict(row) for row in rows]}

@app.get('/demo-profiles/{profile_id}')
def demo_profile(profile_id: str):
    with demo_connection() as connection:
        row = connection.execute('SELECT profile_id, title, summary, features_json FROM demo_profiles WHERE profile_id = ?', (profile_id,)).fetchone()
    if row is None:
        raise HTTPException(404, detail='Example profile not found')
    features = json.loads(row['features_json'])
    probability = score(features)
    decision = probability >= ARTIFACT['threshold']
    return {'profile_id': row['profile_id'], 'title': row['title'], 'summary': row['summary'],
            'source': 'Anonymized historical UCI record; not a current bank customer',
            'features': features, 'default_probability': probability,
            'predicted_class': int(decision), 'decision_threshold': ARTIFACT['threshold'],
            'decision': 'flag_for_review' if decision else 'no_flag'}

def scored_demo_record(row):
    features = json.loads(row['features_json'])
    probability = score(features)
    decision = probability >= ARTIFACT['threshold']
    return {'sample_id': row['sample_id'], 'title': f"Sample {row['sample_id']}",
            'source': 'Anonymized held-out UCI record; not a current bank customer',
            'features': features, 'default_probability': probability,
            'predicted_class': int(decision), 'decision_threshold': ARTIFACT['threshold'],
            'decision': 'flag_for_review' if decision else 'no_flag'}

@app.get('/demo-records/random')
def random_demo_record():
    with demo_connection() as connection:
        row = connection.execute('SELECT sample_id, features_json FROM demo_records ORDER BY RANDOM() LIMIT 1').fetchone()
    if row is None:
        raise HTTPException(503, detail='Demo records are unavailable')
    return scored_demo_record(row)

@app.get('/demo-records/{sample_id}')
def demo_record(sample_id: str):
    if not sample_id.startswith('S-') or len(sample_id) != 6 or not sample_id[2:].isdigit():
        raise HTTPException(422, detail='Use a sample ID such as S-0001')
    with demo_connection() as connection:
        row = connection.execute('SELECT sample_id, features_json FROM demo_records WHERE sample_id = ?', (sample_id,)).fetchone()
    if row is None:
        raise HTTPException(404, detail='Sample ID not found')
    return scored_demo_record(row)

@app.get('/model-info')
def model_info():
    info = {k:ARTIFACT[k] for k in ('model_name','threshold','fp_cost','fn_cost','feature_names','engineered_features','validation_metrics','validation_at_050','test_metrics','test_at_050','baseline_validation_metrics','model_comparison','split_sizes','calibration_audit','group_audit','feature_group_importance')}
    info['test_accuracy_at_050'] = ARTIFACT['test_at_050']['accuracy']
    info['test_accuracy_at_cost_threshold'] = ARTIFACT['test_metrics']['accuracy']
    return info

def prediction_result(features):
    probability=score(features)
    decision=probability>=ARTIFACT['threshold']
    return {'default_probability':probability,'risk_score':probability,'calibrated_probability':None,
            'predicted_class':int(decision),'risk_classification':'high' if decision else 'low',
            'decision':'flag_for_review' if decision else 'no_flag',
            'decision_threshold':ARTIFACT['threshold'],'threshold':ARTIFACT['threshold'],
            'expected_cost_flag':(1-probability)*ARTIFACT['fp_cost'],
            'expected_cost_no_flag':probability*ARTIFACT['fn_cost'],
            'model_version':ARTIFACT.get('model_version','uci-3month-v1')}

@app.post('/predict')
def predict(request:PredictionRequest, http_request:Request):
    client=http_request.client.host if http_request.client else 'unknown'
    calls=PREDICT_CALLS[client]
    now=time.monotonic()
    while calls and calls[0] < now-60: calls.popleft()
    if len(calls)>=60: raise HTTPException(429,detail='Too many predictions; retry in a minute')
    calls.append(now)
    return prediction_result(request.features)

@app.post('/assessment')
def assessment(request:PredictionRequest):
    from uuid import uuid4
    result = prediction_result(request.features)
    if not DATABASE_URL and os.getenv('RENDER'):
        return {**result, 'record_saved': False}
    try:
        with database_connection() as connection:
            connection.execute('''INSERT INTO assessment_summary
                (id, created_at, model_name, probability, threshold, review_flag)
                VALUES ('''+(', '.join(['%s' if DATABASE_URL else '?']*6))+')',
                (str(uuid4()), datetime.now(timezone.utc).isoformat(), ARTIFACT['model_name'],
                 result['default_probability'], result['decision_threshold'], result['predicted_class']))
    except Exception:
        raise HTTPException(503, detail='Assessment could not be saved. Please retry.')
    return {**result, 'record_saved': True}

@app.post('/optimize-threshold')
def optimize(request:CostRequest):
    fp,fn=request.false_positive_cost,request.false_negative_cost
    if not math.isfinite(fp) or not math.isfinite(fn): raise HTTPException(422,detail='Costs must be finite')
    y=ARTIFACT['validation_labels']; prob=ARTIFACT['validation_probabilities']
    threshold=optimize_threshold(y,prob,fp,fn)
    optimal=evaluate(y,prob,threshold,fp,fn)
    standard=evaluate(y,prob,.5,fp,fn)
    return {'optimal_threshold':threshold,'cost_matrix':[[0,fp],[fn,0]],'optimized_validation':optimal,'standard_050_validation':standard,'estimated_cost_reduction':standard['business_cost']-optimal['business_cost'],'note':'Costs and reductions are illustrative validation estimates. The saved /predict policy is unchanged.'}

@app.get('/api/model/comparison')
def model_comparison():
    return {'selected_model':ARTIFACT['model_name'],'models':ARTIFACT['model_comparison'],
            'paired_difference':ARTIFACT['model_difference'],'bootstrap_resamples':500}

@app.get('/api/threshold/sweep')
def sweep():
    return {'split':'validation','rows':ARTIFACT['threshold_sweep'],
            'selected_threshold':ARTIFACT['threshold']}

@app.get('/api/cost/optimal')
def optimal_cost(c_fp:float=2000,c_fn:float=20000):
    if not all(math.isfinite(v) and 0 < v <= 100000000 for v in (c_fp,c_fn)):
        raise HTTPException(422,detail='Costs must be finite, positive, and at most 100 million')
    return optimize(CostRequest(false_positive_cost=c_fp,false_negative_cost=c_fn))

@app.get('/api/cost/sensitivity')
def cost_sensitivity():
    return {'split':'validation','false_positive_cost':ARTIFACT['fp_cost'],
            'rows':ARTIFACT['sensitivity_analysis']}

@app.get('/api/baselines')
def baselines():
    return {'validation':ARTIFACT['validation_baselines'],
            'test_selected':ARTIFACT['test_metrics'],
            'test_standard_050':ARTIFACT['test_at_050']}

@app.get('/api/calibration')
def calibration():
    return {'method':'uncalibrated model probabilities; audited, no recalibration fitted',
            'validation':ARTIFACT['validation_calibration_audit'],
            'test':ARTIFACT['calibration_audit']}

@app.get('/api/importance')
def importance():
    return {'split':'validation','method':'grouped permutation PR-AUC drop',
            'groups':ARTIFACT['feature_group_importance']}

@app.get('/api/fairness')
def fairness():
    return {'split':'test','note':'Descriptive historical group audit, not proof of fairness',
            'groups':ARTIFACT['group_audit']}

@app.get('/api/meta')
def meta():
    return {'dataset':'UCI Default of Credit Card Clients','rows':ARTIFACT['dataset_rows'],
            'target':'default payment next month','default_rate':ARTIFACT['target_rate'],
            'split_sizes':ARTIFACT['split_sizes'],'random_state':ARTIFACT['random_state'],
            'model_version':ARTIFACT['model_version'],'trained_at_utc':ARTIFACT['trained_at_utc'],
            'assumed_costs':{'true_negative':0,'false_positive':ARTIFACT['fp_cost'],
                             'false_negative':ARTIFACT['fn_cost'],'true_positive':0},
            'source':'https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients'}



