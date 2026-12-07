"""Check that MySQL writes contain score metadata, never uploaded account data."""
import pandas as pd
import pytest

from src import storage
from src.dashboard import add_predictions
from src.data_prep import read_customer_csv
from src.settings import INR_PER_TWD


class FakeCursor:
    def __init__(self):
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def executemany(self, sql, rows):
        self.calls.append((sql, rows))

    def execute(self, sql):
        self.calls.append((sql, None))


class FakeConnection:
    def __init__(self, cursor):
        self._cursor = cursor

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def cursor(self):
        return self._cursor


def test_mysql_writes_anonymized_scores(monkeypatch):
    cursor = FakeCursor()
    monkeypatch.setenv('ACCOUNT_HASH_SECRET', 'a-private-demo-secret-with-entropy')
    monkeypatch.setattr(storage, 'connection', lambda: FakeConnection(cursor))
    storage.upsert_accounts({'id:0012': {
        'account': 'visible-only', 'default_probability': .3,
        'risk_category': 'High risk', 'review_priority': 'Priority review',
        'prediction': 'Default flagged', 'analyzed_at': '2026-12-07T10:00:00'}})
    history = pd.DataFrame([{'saved_at': '2026-12-07T10:00:00',
                             'source': 'One account', 'account': '0012',
                             'default_probability': .3,
                             'review_priority': 'Priority review'}])
    storage.append_history(history)
    assert len(cursor.calls) == 2
    assert '0012' not in str(cursor.calls)
    assert 'visible-only' not in str(cursor.calls)
    assert len(cursor.calls[0][1][0][0]) == 64
    assert cursor.calls[0][1][0][2] == .3


def test_mysql_requires_private_hash_secret(monkeypatch):
    monkeypatch.delenv('ACCOUNT_HASH_SECRET', raising=False)
    monkeypatch.setattr(storage, 'setting', lambda name: None)
    with pytest.raises(ValueError, match='ACCOUNT_HASH_SECRET'):
        storage.private_ref('id:0012')


def test_analyzed_inputs_and_scores_share_account_hash(monkeypatch):
    cursor = FakeCursor()
    monkeypatch.setenv('ACCOUNT_HASH_SECRET', 'a-private-demo-secret-with-entropy')
    monkeypatch.setattr(storage, 'connection', lambda: FakeConnection(cursor))
    customers = read_customer_csv('examples/bank_officer_small.csv').head(2)
    scores = [.21, .04]
    priorities = ['Priority review', 'Routine review']
    records = add_predictions({}, customers, scores, priorities, .15, 'now')
    storage.upsert_accounts(records, customers, 'CSV upload')
    assert len(cursor.calls) == 2
    score_rows, input_rows = cursor.calls[0][1], cursor.calls[1][1]
    assert len(input_rows) == len(score_rows) == 2
    assert {row[0] for row in score_rows} == {row[0] for row in input_rows}
    assert 'ID' not in cursor.calls[1][0]
    assert 'default' not in cursor.calls[1][0]
    assert input_rows[0][3] == pytest.approx(float(customers.iloc[0]['LIMIT_BAL']) * INR_PER_TWD)
    assert input_rows[0][4] == float(customers.iloc[0]['PAY_1'])
    assert len(input_rows[0]) == 22  # key, source, time, and 19 model inputs


def test_schema_has_input_table(monkeypatch):
    cursor = FakeCursor()
    monkeypatch.setenv('ACCOUNT_HASH_SECRET', 'a-private-demo-secret-with-entropy')
    monkeypatch.setattr(storage, 'connection', lambda: FakeConnection(cursor))
    storage.initialize()
    assert len(cursor.calls) == 3
    assert 'CREATE TABLE IF NOT EXISTS account_inputs' in cursor.calls[2][0]
    assert 'limit_bal_inr DOUBLE NOT NULL' in cursor.calls[2][0]
