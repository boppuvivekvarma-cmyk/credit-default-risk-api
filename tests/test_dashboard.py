"""Verify session dashboard counts use real scores and stable account keys."""
from datetime import datetime
from io import StringIO

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.cost import score_batch
from src.dashboard import add_predictions, dashboard_counts, dashboard_frame
from src.data_prep import read_customer_csv
from src.settings import MODEL_FILE
from src import storage
from main import app


def test_batch_and_single_account_share_one_collection():
    bundle = joblib.load(MODEL_FILE)
    data = read_customer_csv('examples/bank_officer_small.csv')
    threshold = bundle['threshold']
    scored = score_batch(bundle['model'], data, .07, threshold)
    records = add_predictions({}, scored, scored.default_probability,
                              scored.review_priority, threshold, datetime.now().isoformat())
    assert len(records) == len(data)
    assert dashboard_counts(records)['defaults'] == int((scored.default_probability >= threshold).sum())
    assert dashboard_counts(records)['high'] == int((scored.review_priority == 'Priority review').sum())
    assert dashboard_counts(records)['exposure'] is None
    first = scored.head(1)
    repeated = add_predictions(records, first, first.default_probability,
                               first.review_priority, threshold, datetime.now().isoformat())
    assert len(repeated) == len(records)
    assert dashboard_frame(repeated).account.nunique() == len(data)


def test_missing_id_uses_input_values_and_never_exposes_raw_id():
    bundle = joblib.load(MODEL_FILE)
    data = read_customer_csv('examples/bank_officer_small.csv').drop(columns='ID').head(2)
    scored = score_batch(bundle['model'], data, .07, bundle['threshold'])
    records = add_predictions({}, scored, scored.default_probability,
                              scored.review_priority, bundle['threshold'], 'now')
    assert len(records) == 2
    assert all(not key.startswith('id:') for key in records)


def test_overview_empty_and_populated_render(monkeypatch):
    monkeypatch.setattr(storage, 'configured', lambda: False)
    import main
    main.memory_accounts = {}
    client = TestClient(app)
    assert client.get('/api/overview').json()['counts']['total'] == 0
    main.memory_accounts = {
        'id:0012': {'account': 'ANON1', 'default_probability': .3,
                    'risk_category': 'High risk', 'review_priority': 'Priority review',
                    'prediction': 'Default flagged', 'analyzed_at': '2026-12-07T10:00:00'}}
    response = client.get('/api/overview').json()
    assert response['counts']['total'] == 1
    assert response['counts']['high'] == 1
    assert response['counts']['exposure'] is None
    main.memory_accounts = {}


def test_overview_lists_highest_default_estimates_first(monkeypatch):
    monkeypatch.setattr(storage, 'configured', lambda: False)
    import main
    main.memory_accounts = {
        name: {'account': name, 'default_probability': probability,
               'risk_category': 'High risk', 'review_priority': 'Priority review',
               'prediction': 'Default flagged', 'analyzed_at': timestamp}
        for name, probability, timestamp in [
            ('older-high', .8, '2026-12-01'),
            ('newer-low', .1, '2026-12-08'),
            ('middle', .4, '2026-12-04'),
        ]
    }
    try:
        rows = TestClient(app).get('/api/overview').json()['recent']
        assert [row['account'] for row in rows] == ['older-high', 'middle', 'newer-low']
    finally:
        main.memory_accounts = {}


def test_invalid_uploads_cannot_enter_dashboard():
    sample = read_customer_csv('examples/bank_officer_small.csv').head(1)
    for broken in (sample.drop(columns='PAY_1'),
                   sample.assign(PAY_1=None),
                   sample.assign(BILL_AMT1='not a number')):
        with pytest.raises((ValueError, TypeError)):
            read_customer_csv(StringIO(broken.to_csv(index=False)))
    assert dashboard_counts({})['total'] == 0


def test_api_serves_frontend_and_rejects_missing_inputs(monkeypatch):
    monkeypatch.setattr(storage, 'configured', lambda: False)
    client = TestClient(app)
    assert client.get('/').status_code == 200
    assert 'Review one account' in client.get('/').text
    assert client.post('/api/predict', json={'account': {'LIMIT_BAL': 100000}}).status_code == 422


def test_api_one_row_batch_lookup_and_download(monkeypatch):
    monkeypatch.setattr(storage, 'configured', lambda: False)
    import main
    main.memory_accounts = {}
    client = TestClient(app)
    sample = client.get('/api/sample?count=2')
    assert sample.status_code == 200
    frame = pd.read_csv(StringIO(sample.text), dtype={'ID': str})
    assert len(frame) == 2
    one = frame.head(1).to_csv(index=False).encode()
    single = client.post('/api/single', files={'file': ('one.csv', one, 'text/csv')})
    assert single.status_code == 200, single.text
    assert 0 <= single.json()['default_probability'] <= 1
    batch = client.post('/api/batch', files={'file': ('sample.csv', sample.content, 'text/csv')})
    assert batch.status_code == 200, batch.text
    assert len(batch.json()['rows']) == 2
    assert {'default_probability','review_priority','estimated_loss_inr_approx'} <= set(batch.json()['rows'][0])
    lookup = client.post('/api/lookup?customer_id='+frame.ID.iloc[0],
                         files={'file': ('one.csv', one, 'text/csv')})
    assert lookup.status_code == 200
    assert len(lookup.json()['matches']) == 1
    prediction = client.post('/api/predict', json={
        'account': lookup.json()['matches'][0]['account'], 'source': 'CSV ID search'})
    assert prediction.status_code == 200, prediction.text
    assert 0 <= prediction.json()['default_probability'] <= 1
    assert client.get('/api/overview').json()['counts']['total'] == 2
    missing = client.post('/api/batch', files={'file': ('bad.csv', b'ID,LIMIT_BAL\n1,1000', 'text/csv')})
    assert missing.status_code == 422
    saved = client.post('/api/batch/history', files={'file': ('sample.csv', sample.content, 'text/csv')})
    assert saved.json()['saved'] == 2
    assert len(client.get('/api/history').json()['rows']) >= 2
    policy = client.post('/api/policy', json={'cost_fp': 10000, 'cost_fn': 50000,
                                               'selected_threshold': .5})
    assert policy.status_code == 200
    assert policy.json()['selected']['total_cost'] >= 0
    main.memory_accounts = {}
    main.memory_history = []
