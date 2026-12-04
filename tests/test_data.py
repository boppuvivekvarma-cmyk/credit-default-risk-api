"""Protect the feature schema and leak-free data split."""
import numpy as np
import pytest
import joblib

from src.data_prep import MODEL_COLUMNS, clean_data, load_data, split_data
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
        clean_data(sample, require_target=False)
