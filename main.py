"""FastAPI service for the credit review demonstration.

The saved training pipeline is loaded once; requests never retrain it.
Only anonymized teaching records should be sent to this public service.
"""
from contextlib import asynccontextmanager
from datetime import datetime
from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src import storage
from src.cost import (best_threshold, counts, expected_loss, low_cutoff_for_capacity,
                      score_batch, sensitivity_table, threshold_table, zone)
from src.dashboard import add_predictions, dashboard_counts
from src.data_prep import (MODEL_COLUMNS, MONEY_COLUMNS, clean_data,
                           lookup_account, read_customer_csv)
from src.reasons import explain_customer
from src.settings import INR_PER_TWD, MODEL_FILE

ROOT = Path(__file__).resolve().parent
bundle = joblib.load(MODEL_FILE)
model = bundle['model']
threshold = float(bundle['threshold'])
labels = bundle['validation_labels']
probabilities = bundle['validation_probabilities']
default_fp = int(bundle['cost_fp'])
default_fn = int(bundle['cost_fn'])
memory_accounts = {}
memory_history = []
explainer = None


@asynccontextmanager
async def lifespan(_app):
    if storage.configured():
        storage.initialize()
    yield


app = FastAPI(title='Credit Risk Review', lifespan=lifespan)
app.mount('/static', StaticFiles(directory=ROOT / 'static'), name='static')


class SingleRequest(BaseModel):
    account: dict
    low_cutoff: float = Field(default=0.07, ge=0, le=1)
    source: str = 'Manual entry'
    save_history: bool = False


class PolicyRequest(BaseModel):
    cost_fp: int = Field(default=default_fp, ge=0, le=1_000_000_000)
    cost_fn: int = Field(default=default_fn, ge=0, le=1_000_000_000)
    selected_threshold: float = Field(default=threshold, ge=0, le=1)


def account_frame(raw):
    """Validate INR input and convert money to the model's training units."""
    if not isinstance(raw, dict):
        raise ValueError('Provide one account object.')
    frame = pd.DataFrame([raw])
    for column in MONEY_COLUMNS:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors='raise') / INR_PER_TWD
    return clean_data(frame, require_target=False)


def save_scores(frame, scores, priorities, source):
    global memory_accounts
    if source not in ('Manual entry', 'Single CSV', 'CSV ID search', 'CSV upload'):
        raise ValueError('Unknown analysis source.')
    previous = {} if storage.configured() else memory_accounts
    updated = add_predictions(previous, frame, scores, priorities, threshold,
                              datetime.now().astimezone().isoformat(timespec='microseconds'))
    if storage.configured():
        storage.upsert_accounts(updated, frame, source)
    else:
        memory_accounts = updated


def save_history(account, probability, priority, source):
    row = {'saved_at': datetime.now().astimezone().isoformat(timespec='microseconds'),
           'source': source, 'account': str(account),
           'default_probability': float(probability), 'review_priority': priority}
    if storage.configured():
        storage.append_history(pd.DataFrame([row]))
    else:
        memory_history.append(row)


def public_account(customer):
    result = {name: float(customer[name]) * (INR_PER_TWD if name in MONEY_COLUMNS else 1)
              for name in MODEL_COLUMNS}
    if 'ID' in customer and pd.notna(customer['ID']):
        result['ID'] = str(customer['ID'])
    return result


def score_one(frame, low_cutoff, source, history=False):
    global explainer
    if low_cutoff > threshold:
        raise ValueError('Routine cutoff cannot exceed the saved review cutoff.')
    customer = frame.iloc[0].to_dict()
    probability = float(model.predict_proba(frame[MODEL_COLUMNS])[0, 1])
    priority = str(zone([probability], low_cutoff, threshold)[0])
    save_scores(frame, [probability], [priority], source)
    if history:
        save_history(customer.get('ID', 'Manual entry'), probability, priority, source)
    reasons = []
    try:
        if explainer is None:
            import shap
            explainer = shap.TreeExplainer(model.named_steps['classifier'])
        reasons = [{'text': label, 'impact': impact}
                   for label, impact in explain_customer(model, customer, explainer)]
    except (AttributeError, ValueError, ImportError, IndexError):
        pass
    result = {'account': public_account(customer), 'default_probability': probability,
              'review_priority': priority,
              'risk_band': {'Routine review': 'Low', 'Manual review': 'Medium',
                            'Priority review': 'High'}[priority],
              'prediction': 'Default flagged' if probability >= threshold else 'Not flagged',
              'threshold': threshold,
              'estimated_loss_inr_approx': float(expected_loss(probability, customer['LIMIT_BAL']) * INR_PER_TWD),
              'reasons': reasons}
    if customer['PAY_1'] > 0:
        changed = customer.copy()
        changed['PAY_1'] = -1
        result['paid_on_time_scenario'] = float(model.predict_proba(pd.DataFrame([changed])[MODEL_COLUMNS])[0, 1])
    return result


@app.get('/')
def index():
    return FileResponse(ROOT / 'static' / 'index.html')


@app.get('/health')
def health():
    return {'status': 'ok', 'model_loaded': True, 'database_configured': storage.configured()}


@app.get('/api/config')
def config():
    return {'threshold': threshold, 'low_cutoff': round(threshold / 2, 2),
            'cost_fp': default_fp, 'cost_fn': default_fn,
            'model_columns': MODEL_COLUMNS, 'database_configured': storage.configured(),
            'inr_per_twd': INR_PER_TWD}


@app.get('/api/overview')
def overview():
    records = storage.load_accounts() if storage.configured() else memory_accounts
    rows = sorted(records.values(), key=lambda item: item['default_probability'], reverse=True)
    return {'counts': dashboard_counts(records), 'recent': rows[:10],
            'risk_distribution': {risk: sum(row['risk_category'] == risk for row in rows)
                                  for risk in ('Low risk', 'Medium risk', 'High risk')},
            'storage': 'MySQL' if storage.configured() else 'server memory'}


@app.post('/api/predict')
def predict(request: SingleRequest):
    try:
        return score_one(account_frame(request.account), request.low_cutoff,
                         request.source, request.save_history)
    except (ValueError, TypeError, KeyError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


async def csv_frame(upload: UploadFile):
    if not upload.filename or not upload.filename.lower().endswith('.csv'):
        raise HTTPException(status_code=422, detail='Choose a CSV file.')
    content = await upload.read(10_000_001)
    if len(content) > 10_000_000:
        raise HTTPException(status_code=413, detail='CSV is too large (10 MB maximum).')
    try:
        data = read_customer_csv(BytesIO(content), amounts_in_inr=True)
        if len(data) > 30_000:
            raise ValueError('Use at most 30,000 accounts per file.')
        return data
    except (ValueError, UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise HTTPException(status_code=422, detail=f'CSV could not be scored: {error}') from error


@app.post('/api/upload')
async def upload_csv(file: UploadFile = File(...)):
    data = await csv_frame(file)
    return {'rows': len(data), 'has_id': 'ID' in data,
            'columns': list(data.columns)}


@app.post('/api/single')
async def single_csv(file: UploadFile = File(...), low_cutoff: float = 0.07):
    data = await csv_frame(file)
    if len(data) != 1:
        raise HTTPException(status_code=422, detail='This page accepts exactly one account. Use Review a file for multiple rows.')
    try:
        return score_one(data, low_cutoff, 'Single CSV')
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post('/api/lookup')
async def lookup(file: UploadFile = File(...), customer_id: str = ''):
    data = await csv_frame(file)
    try:
        matches = lookup_account(data, customer_id)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    if matches.empty:
        raise HTTPException(status_code=404, detail='Customer ID not found in this CSV.')
    return {'matches': [{'csv_row': int(index) + 2, 'account': public_account(row)}
                        for index, row in matches.iterrows()], 'duplicate': len(matches) > 1}


@app.post('/api/batch')
async def batch(file: UploadFile = File(...), low_cutoff: float = 0.07,
                manual_capacity: int | None = None):
    data = await csv_frame(file)
    if not 0 <= low_cutoff <= threshold:
        raise HTTPException(status_code=422, detail='Routine cutoff is outside the allowed range.')
    if manual_capacity is not None and manual_capacity < 0:
        raise HTTPException(status_code=422, detail='Manual capacity cannot be negative.')
    scored = score_batch(model, data, low_cutoff, threshold)
    if manual_capacity is not None:
        low_cutoff = low_cutoff_for_capacity(scored.default_probability, threshold, manual_capacity)
        scored['review_priority'] = zone(scored.default_probability, low_cutoff, threshold)
    save_scores(scored, scored.default_probability, scored.review_priority, 'CSV upload')
    rows = []
    for _, row in scored.iterrows():
        item = public_account(row)
        item.update({'csv_row': int(row['CSV row']), 'default_probability': float(row['default_probability']),
                     'review_priority': str(row['review_priority']),
                     'prediction': 'Default flagged' if row['default_probability'] >= threshold else 'Not flagged',
                     'estimated_loss_inr_approx': float(row['expected_loss'] * INR_PER_TWD)})
        rows.append(item)
    return {'rows': rows, 'low_cutoff': low_cutoff,
            'summary': {'total': len(rows),
                        'priority': sum(row['review_priority'] == 'Priority review' for row in rows),
                        'average_probability': float(scored.default_probability.mean()),
                        'estimated_loss_inr_approx': float(scored.expected_loss.sum() * INR_PER_TWD)}}


@app.post('/api/batch/history')
async def save_batch_history(file: UploadFile = File(...), low_cutoff: float = 0.07):
    data = await csv_frame(file)
    if not 0 <= low_cutoff <= threshold:
        raise HTTPException(status_code=422, detail='Routine cutoff is outside the allowed range.')
    scored = score_batch(model, data, low_cutoff, threshold)
    saved_at = datetime.now().astimezone().isoformat(timespec='microseconds')
    history_rows = pd.DataFrame({
        'saved_at': [saved_at] * len(scored), 'source': ['CSV upload'] * len(scored),
        'account': scored['ID'].astype(str).to_list() if 'ID' in scored else
                   [f'CSV row {n}' for n in scored['CSV row']],
        'default_probability': scored['default_probability'].to_list(),
        'review_priority': scored['review_priority'].to_list()})
    if storage.configured():
        storage.append_history(history_rows)
    else:
        memory_history.extend(history_rows.to_dict(orient='records'))
    return {'saved': len(history_rows)}


@app.get('/api/history')
def history():
    data = storage.load_history() if storage.configured() else pd.DataFrame(memory_history)
    return {'rows': data.to_dict(orient='records') if not data.empty else []}


@app.post('/api/history')
def add_history(request: SingleRequest):
    try:
        frame = account_frame(request.account)
        result = score_one(frame, request.low_cutoff, request.source, True)
        return {'saved': True, 'result': result}
    except (ValueError, TypeError, KeyError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post('/api/policy')
def policy(request: PolicyRequest):
    table = threshold_table(labels, probabilities, request.cost_fp, request.cost_fn)
    optimal = best_threshold(table)
    actual = counts(labels, probabilities, request.selected_threshold)
    actual['total_cost'] = actual['false_positive'] * request.cost_fp + actual['false_negative'] * request.cost_fn
    return {'optimal_threshold': optimal, 'selected_threshold': request.selected_threshold,
            'theoretical_threshold': request.cost_fp / (request.cost_fp + request.cost_fn)
                                     if request.cost_fp + request.cost_fn else None,
            'selected': actual, 'curve': table[['threshold', 'total_cost']].to_dict(orient='records'),
            'sensitivity': sensitivity_table(labels, probabilities, request.cost_fp).to_dict(orient='records')}


@app.get('/api/sample')
def sample(count: int = 30):
    if not 1 <= count <= 500:
        raise HTTPException(status_code=422, detail='Choose 1 to 500 sample accounts.')
    data = read_customer_csv(ROOT / 'examples' / 'bank_officer_large.csv').head(count).copy()
    data[MONEY_COLUMNS] = (data[MONEY_COLUMNS] * INR_PER_TWD).round(2)
    return Response(data.to_csv(index=False), media_type='text/csv',
                    headers={'Content-Disposition': f'attachment; filename="credit_review_sample_{count}.csv"'})


@app.get('/api/template')
def template():
    csv = pd.DataFrame(columns=['ID'] + MODEL_COLUMNS).to_csv(index=False)
    return Response(csv, media_type='text/csv',
                    headers={'Content-Disposition': 'attachment; filename="credit_review_template.csv"'})
