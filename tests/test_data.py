"""Protect the feature schema and leak-free data split."""
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import joblib
import shap

from src.cost import score_batch
from src.data_prep import MODEL_COLUMNS, load_data, read_customer_csv, split_data
from src.features import FEATURE_COLUMNS, add_features
from src.settings import MODEL_FILE


def test_only_payment_history_is_used():
    for excluded in ('ID', 'SEX', 'AGE', 'MARRIAGE', 'EDUCATION', 'default'):
        assert excluded not in MODEL_COLUMNS
        assert excluded not in FEATURE_COLUMNS
    assert len(MODEL_COLUMNS) == 19
    assert joblib.load(MODEL_FILE)['input_columns'] == MODEL_COLUMNS


def test_engineered_features_are_finite():
    features = add_features(load_data().head(50))
    assert np.isfinite(features.to_numpy()).all()


def test_splits_do_not_overlap():
    train, validation, test = split_data(load_data())
    assert (len(train), len(validation), len(test)) == (18000, 6000, 6000)
    assert not set(train.index) & set(validation.index)
    assert not set(train.index) & set(test.index)
    assert not set(validation.index) & set(test.index)


def test_invalid_batch_is_rejected():
    sample = load_data().head(1).drop(columns=['BILL_AMT6'])
    with pytest.raises(ValueError, match='BILL_AMT6'):
        read_customer_csv(StringIO(sample.to_csv(index=False)))


def test_one_row_upload_uses_saved_model():
    """Check that a CSV row produces a real probability and a review priority."""
    sample = load_data().head(1).drop(columns=['default'])
    uploaded = read_customer_csv(StringIO(sample.to_csv(index=False)))
    bundle = joblib.load(MODEL_FILE)
    scored = score_batch(bundle['model'], uploaded, .07, bundle['threshold'])
    assert len(scored) == 1
    assert 0 <= scored['default_probability'].iloc[0] <= 1
    assert scored['review_priority'].iloc[0] in ('Routine review', 'Manual review', 'Priority review')


def test_shap_explanation_reconstructs_saved_model_probability():
    """Individual explanations must belong to the actual saved predictor."""
    bundle = joblib.load(MODEL_FILE)
    model = bundle['model']
    customer = load_data().head(1)[MODEL_COLUMNS]
    engineered = add_features(customer)
    scaled = model.named_steps['scaler'].transform(engineered)
    explainer = shap.TreeExplainer(model.named_steps['classifier'])
    contributions = explainer.shap_values(scaled)[0, :, 1]
    reconstructed = explainer.expected_value[1] + contributions.sum()
    assert reconstructed == pytest.approx(model.predict_proba(customer)[0, 1], abs=1e-8)


def test_batch_download_columns_match_scored_rows():
    """Check the exported CSV retains each input row and its real score."""
    sample = load_data().head(2).drop(columns=['default'])
    uploaded = read_customer_csv(StringIO(sample.to_csv(index=False)))
    bundle = joblib.load(MODEL_FILE)
    scored = score_batch(bundle['model'], uploaded, .07, bundle['threshold'])
    downloaded = pd.read_csv(StringIO(scored.to_csv(index=False)))
    assert downloaded['CSV row'].tolist() == [2, 3]
    assert downloaded['ID'].tolist() == sample['ID'].tolist()
    assert {'default_probability', 'review_priority', 'expected_loss'} <= set(downloaded)


@pytest.mark.parametrize('name,rows', [
    ('bank_officer_single.csv', 1), ('bank_officer_small.csv', 10),
    ('bank_officer_upload.csv', 30), ('bank_officer_large.csv', 500)])
def test_practice_csv_is_ready_to_score(name, rows):
    """Keep every downloadable example compatible with the deployed model."""
    data = read_customer_csv(Path('examples') / name)
    assert len(data) == rows
    assert {'default', 'SEX', 'AGE', 'MARRIAGE', 'EDUCATION'}.isdisjoint(data)
    bundle = joblib.load(MODEL_FILE)
    scored = score_batch(bundle['model'], data, .07, bundle['threshold'])
    assert len(scored) == rows
    assert scored['default_probability'].between(0, 1).all()
