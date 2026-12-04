import numpy as np
from fastapi.testclient import TestClient

from main import ARTIFACT, SIX_ARTIFACT, app
from train_model import RAW, SIX_RAW, evaluate, optimize_threshold

client = TestClient(app)


def test_cost_math():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([.1, .4, .35, .8])
    metrics = evaluate(labels, probabilities, .5, 2, 20)
    assert metrics['false_positives'] == 0
    assert metrics['false_negatives'] == 1
    assert metrics['business_cost'] == 20
    assert optimize_threshold(labels, probabilities, 2, 20) == .34


def test_backend_health_and_model_results():
    assert client.get('/health').json()['status'] == 'ok'
    assert client.get('/model-info').json()['model_name'] == ARTIFACT['model_name']
    assert client.get('/six-month/model-info').json()['model_name'] == SIX_ARTIFACT['model_name']
    assert len(client.get('/threshold-sweep').json()['rows']) == 101


def test_three_month_prediction_validation():
    invalid = client.post('/predict', json={'features': {'LIMIT_BAL': 20000}})
    assert invalid.status_code == 422
    features = {name: 0 for name in RAW}
    features['LIMIT_BAL'] = 20000
    result = client.post('/predict', json={'features': features})
    assert result.status_code == 200
    assert 0 <= result.json()['default_probability'] <= 1
    assert client.post('/predict', json={'features': {**features, 'ID': 1}}).status_code == 422


def test_six_month_id_uses_same_pipeline():
    historical = client.get('/six-month/by-id/1')
    assert historical.status_code == 200
    record = historical.json()
    assert set(record['features']) == set(SIX_RAW)
    manual = client.post('/six-month/predict', json={'features': record['features']})
    assert manual.status_code == 200
    assert manual.json()['default_probability'] == record['default_probability']
    assert client.get('/six-month/by-id/30001').status_code == 422


def test_threshold_uses_validation_data_and_changed_costs():
    default = client.post('/optimize-threshold', json={})
    changed = client.post('/optimize-threshold', json={
        'false_positive_cost': 5000, 'false_negative_cost': 10000})
    assert default.status_code == changed.status_code == 200
    for result in (default.json(), changed.json()):
        assert result['optimized_validation']['business_cost'] <= result['standard_050_validation']['business_cost']
        assert result['estimated_cost_reduction'] >= 0
    assert client.post('/optimize-threshold', json={'false_positive_cost': 0}).status_code == 422
