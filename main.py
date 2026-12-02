"""FastAPI inference from the locally trained model.pkl."""
from pathlib import Path
import math
import json
import os
import sqlite3
from datetime import datetime, timezone
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from train_model import RAW, optimize_threshold, evaluate

ARTIFACT = joblib.load(Path(__file__).resolve().parent/'model.pkl')
app = FastAPI(title='Credit Default Risk Prediction with Cost-Sensitive Decisions')
FRONTEND = Path(__file__).resolve().parent / 'frontend'
app.mount('/static', StaticFiles(directory=FRONTEND), name='static')
DATABASE_URL = os.getenv('DATABASE_URL', '').strip()
LOCAL_DATABASE = Path(__file__).resolve().parent / 'assessments.sqlite3'
DEMO_DATABASE = Path(__file__).resolve().parent / 'demo_profiles.sqlite3'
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

@app.on_event('startup')
def start_database():
    if DATABASE_URL or not os.getenv('RENDER'):
        prepare_database()

@app.get('/', include_in_schema=False)
def home():
    return FileResponse(FRONTEND / 'index.html')

class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    features: dict[str, float]

class CostRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    false_positive_cost: float = Field(default=2000, gt=0)
    false_negative_cost: float = Field(default=20000, gt=0)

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

@app.post('/predict')
def predict(request:PredictionRequest):
    probability=score(request.features)
    decision=probability>=ARTIFACT['threshold']
    return {'default_probability':probability,'predicted_class':int(decision),'risk_classification':'high' if decision else 'low','decision':'flag_for_review' if decision else 'no_flag','decision_threshold':ARTIFACT['threshold']}

@app.post('/assessment')
def assessment(request:PredictionRequest):
    from uuid import uuid4
    result = predict(request)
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



