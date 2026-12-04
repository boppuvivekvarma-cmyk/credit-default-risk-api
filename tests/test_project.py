import numpy as np
import sqlite3
from fastapi.testclient import TestClient
from sklearn.model_selection import train_test_split

from main import app
import main
from train_model import RAW, evaluate, optimize_threshold, threshold_sweep


def test_cost_and_threshold_on_small_example():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.35, 0.8])
    measured = evaluate(labels, probabilities, 0.5, 2, 20)
    assert measured['confusion_matrix'] == [[2, 0], [1, 1]]
    assert measured['business_cost'] == 20
    assert optimize_threshold(labels, probabilities, 2, 20) == 0.34
    rows = threshold_sweep(labels, probabilities, 2, 20)
    assert len(rows) == 101
    assert rows[50]['fp'] == 0 and rows[50]['fn'] == 1


def test_split_indices_do_not_overlap():
    indices = np.arange(30000)
    labels = np.tile([0, 1, 0, 0, 0], 6000)
    train_val, test = train_test_split(indices, test_size=.2, stratify=labels, random_state=42)
    train, validation = train_test_split(
        train_val, test_size=.25, stratify=labels[train_val], random_state=42)
    assert len(train) == 18000 and len(validation) == len(test) == 6000
    assert not (set(train) & set(validation) or set(train) & set(test) or set(validation) & set(test))


def test_predict_validation_and_cost_edges():
    client = TestClient(app)
    assert client.get('/health').status_code == 200
    assert client.post('/predict', json={'features': {'LIMIT_BAL': 20000}}).status_code == 422
    assert client.post('/predict', json={'features': {name: 0 for name in RAW}}).status_code == 422
    assert client.get('/api/cost/optimal?c_fp=0&c_fn=20000').status_code == 422
    assert client.get('/api/cost/optimal?c_fp=1&c_fn=1000000000').status_code == 422
    assert client.get('/api/cost/optimal?c_fp=1&c_fn=100000').status_code == 200


def test_demo_id_is_lookup_only():
    client = TestClient(app)
    first = client.get('/demo-records/S-0001')
    assert first.status_code == 200
    result = first.json()
    assert set(result['features']) == set(RAW)
    assert 'sample_id' not in result['features']
    assert client.get('/demo-records/S-0001').json()['default_probability'] == result['default_probability']
    assert client.get('/demo-records/S-9999').status_code == 404


def test_evidence_routes_match_saved_artifact():
    client = TestClient(app)
    assert len(client.get('/api/threshold/sweep').json()['rows']) == 101
    assert {row['name'] for row in client.get('/api/model/comparison').json()['models']} == {
        'Logistic Regression', 'SVM', 'Decision Tree', 'Random Forest', 'Gradient Boosting'}
    assert len(client.get('/api/cost/sensitivity').json()['rows']) == 6
    assert client.get('/api/baselines').json()['validation']['selected']['cost'] > 0
    assert client.get('/api/calibration').json()['test']['brier_score'] > 0
    assert len(client.get('/api/importance').json()['groups']) == 4
    assert client.get('/api/fairness').json()['groups']['age'][0]['flag_rate'] >= 0
    assert client.get('/api/meta').json()['split_sizes']['test'] == 6000
    assert client.get('/methodology').status_code == 200
    assert client.get('/research').status_code == 200
    assert client.get('/research/pr-curves/repayment').headers['content-type'] == 'image/png'
    assert client.get('/research/pr-curves/six-month').headers['content-type'] == 'image/png'


def test_six_month_id_and_entered_details_use_same_model():
    client = TestClient(app)
    historical = client.get('/six-month/by-id/1')
    assert historical.status_code == 200
    record = historical.json()
    assert 'default payment next month' not in record
    assert 'ID' not in record['features']
    entered = client.post('/six-month/predict', json={'features': record['features']})
    assert entered.status_code == 200
    assert entered.json()['estimated_default_probability'] == record['estimated_default_probability']
    assert entered.json()['decision_threshold'] == record['decision_threshold']
    assert client.get('/six-month/by-id/30001').status_code == 422
    assert client.post('/six-month/predict', json={'features': {'LIMIT_BAL': 1000}}).status_code == 422
    assert client.get('/six-month/model-info').json()['split_sizes']['test'] == 6000


def test_complaint_submission_is_saved_and_validated(tmp_path, monkeypatch):
    database = tmp_path / 'complaints.sqlite3'
    monkeypatch.setattr(main, 'LOCAL_DATABASE', database)
    monkeypatch.setattr(main, 'DATABASE_URL', '')
    monkeypatch.delenv('RENDER', raising=False)
    main.COMPLAINT_CALLS.clear()
    client = TestClient(app)
    payload = {'issue_type': 'result_unclear',
               'description': 'The result wording is difficult to understand.'}
    response = client.post('/complaints', json=payload)
    assert response.status_code == 201
    assert response.json()['reference'].startswith('CP-')
    with sqlite3.connect(database) as connection:
        saved = connection.execute('SELECT issue_type, description, status FROM complaints').fetchone()
    assert saved == (payload['issue_type'], payload['description'], 'received')
    assert client.post('/complaints', json={'issue_type': 'other', 'description': '   '}).status_code == 422
    assert client.post('/complaints', json={'issue_type': 'unknown', 'description': payload['description']}).status_code == 422


def test_correction_requires_review_before_sample_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'LOCAL_DATABASE', tmp_path / 'corrections.sqlite3')
    monkeypatch.setattr(main, 'DATABASE_URL', '')
    monkeypatch.delenv('RENDER', raising=False)
    monkeypatch.setenv('REVIEW_API_KEY', 'test-reviewer-key')
    main.CORRECTION_CALLS.clear()
    client = TestClient(app)
    before = client.get('/six-month/by-id/78').json()
    original = before['features']['BILL_AMT6'] * 2.81
    payload = {'dataset_id': 78, 'month': 1,
               'proposed_bill_inr': round(original + 100, 2),
               'proposed_paid_inr': round(before['features']['PAY_AMT6'] * 2.81, 2),
               'reason': 'The first month bill on this sample looks too low.'}
    created = client.post('/correction-requests', json=payload)
    assert created.status_code == 201
    reference = created.json()['reference']
    assert client.get(f'/correction-requests/{reference}').json()['status'] == 'pending_review'
    assert client.get('/six-month/by-id/78').json()['features']['BILL_AMT6'] == before['features']['BILL_AMT6']
    assert client.get('/review/correction-requests').status_code == 403
    headers = {'X-Review-Key': 'test-reviewer-key'}
    queue = client.get('/review/correction-requests', headers=headers).json()['pending_requests']
    assert any(row['reference'] == reference for row in queue)
    approved = client.post(f'/review/correction-requests/{reference}', headers=headers,
                           json={'decision': 'approved', 'note': 'Verified against the demo source document.'})
    assert approved.status_code == 200
    after = client.get('/six-month/by-id/78').json()
    assert 1 in after['approved_correction_months']
    assert round(after['features']['BILL_AMT6'] * 2.81, 2) == payload['proposed_bill_inr']
    assert client.get(f'/correction-requests/{reference}').json()['status'] == 'approved'
    assert client.post(f'/review/correction-requests/{reference}', headers=headers,
                       json={'decision': 'approved', 'note': 'Already reviewed this request.'}).status_code == 409


def test_employee_preview_uses_real_sample_predictions():
    client = TestClient(app)
    assert client.get('/employee-demo').status_code == 200
    queue = client.get('/employee-demo/cases?offset=0&limit=3')
    assert queue.status_code == 200
    cases = queue.json()['cases']
    assert [case['dataset_id'] for case in cases] == [1, 2, 3]
    first = client.get('/six-month/by-id/1').json()
    assert cases[0]['estimated_default_probability'] == first['estimated_default_probability']
    assert cases[0]['flagged_for_review'] == (first['decision'] == 'flag_for_review')
    assert client.get('/employee-demo/cases?limit=100').status_code == 422
    assert queue.json()['total'] == 30000
    high = client.get('/employee-demo/cases?sort=risk_high&limit=10').json()['cases']
    assert all(high[i]['estimated_default_probability'] >= high[i+1]['estimated_default_probability']
               for i in range(len(high)-1))
    unpaid = client.get('/employee-demo/cases?sort=underpaid&limit=10').json()['cases']
    assert all(unpaid[i]['underpaid_months'] >= unpaid[i+1]['underpaid_months']
               for i in range(len(unpaid)-1))
    flagged = client.get('/employee-demo/cases?filter=flagged&limit=2').json()
    unflagged = client.get('/employee-demo/cases?filter=unflagged&limit=2').json()
    assert flagged['total'] + unflagged['total'] == 30000
    assert all(case['flagged_for_review'] for case in flagged['cases'])
    assert all(not case['flagged_for_review'] for case in unflagged['cases'])
