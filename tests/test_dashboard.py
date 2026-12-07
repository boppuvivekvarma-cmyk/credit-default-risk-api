"""Verify session dashboard counts use real scores and stable account keys."""
from datetime import datetime
from io import StringIO
from pathlib import Path

import joblib
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.cost import score_batch
from src.dashboard import add_predictions, dashboard_counts, dashboard_frame
from src.data_prep import read_customer_csv
from src.settings import MODEL_FILE
from src import storage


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
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'app.py', default_timeout=60).run()
    assert app.sidebar.radio[0].value == 'Overview Dashboard'
    assert not app.exception
    assert sum('kpi-number">0<' in item.value for item in app.markdown) == 5
    assert any('kpi-number">N/A<' in item.value for item in app.markdown)
    app.session_state.dashboard_records = {
        'id:0012': {'account': 'ANON1', 'default_probability': .3,
                    'risk_category': 'High risk', 'review_priority': 'Priority review',
                    'prediction': 'Default flagged', 'analyzed_at': '2026-12-07T10:00:00'}}
    app.run()
    assert not app.exception
    assert sum('kpi-number">1<' in item.value for item in app.markdown) == 3
    assert any('kpi-number">N/A<' in item.value for item in app.markdown)


def test_invalid_uploads_cannot_enter_dashboard():
    sample = read_customer_csv('examples/bank_officer_small.csv').head(1)
    for broken in (sample.drop(columns='PAY_1'),
                   sample.assign(PAY_1=None),
                   sample.assign(BILL_AMT1='not a number')):
        with pytest.raises((ValueError, TypeError)):
            read_customer_csv(StringIO(broken.to_csv(index=False)))
    assert dashboard_counts({})['total'] == 0


def test_manual_repayment_choices_are_plain_language(monkeypatch):
    monkeypatch.setattr(storage, 'configured', lambda: False)
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'app.py', default_timeout=60).run()
    app.sidebar.radio[0].set_value('Review one account').run()
    app.radio[0].set_value('Enter details manually').run()
    assert not app.exception
    assert len([item for item in app.selectbox if item.label == 'Repayment status']) == 6
    assert app.selectbox[0].options[:3] == [
        'Choose a status', 'Paid on time', 'Revolving balance / no recorded delay']
    assert all('-2' not in option for option in app.selectbox[0].options)
