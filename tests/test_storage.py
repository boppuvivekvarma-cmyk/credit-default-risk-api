"""Check that MySQL writes contain score metadata, never uploaded account data."""
import pandas as pd
import pytest

from src import storage


class FakeCursor:
    def __init__(self):
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def executemany(self, sql, rows):
        self.calls.append((sql, rows))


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
