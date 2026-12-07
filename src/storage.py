"""Optional MySQL storage for anonymized demo results.

Set MYSQL_URL=mysql+pymysql://user:password@host:3306/database.
The database must exist; this module creates only its two application tables.
"""
import os
from contextlib import contextmanager
from hashlib import sha256
import hmac
from urllib.parse import unquote, urlparse

import pandas as pd


def configured():
    return bool(os.getenv('MYSQL_URL'))


def private_ref(value):
    secret = os.getenv('ACCOUNT_HASH_SECRET')
    if not secret or len(secret) < 16:
        raise ValueError('Set ACCOUNT_HASH_SECRET to a private random value of at least 16 characters.')
    return hmac.new(secret.encode('utf-8'), value.encode('utf-8'), sha256).hexdigest()


@contextmanager
def connection():
    import pymysql

    url = urlparse(os.environ['MYSQL_URL'])
    if url.scheme not in ('mysql', 'mysql+pymysql') or not url.hostname or not url.path.strip('/'):
        raise ValueError('MYSQL_URL must include a MySQL host and database name.')
    conn = pymysql.connect(host=url.hostname, port=url.port or 3306,
                           user=unquote(url.username or ''),
                           password=unquote(url.password or ''),
                           database=unquote(url.path.lstrip('/')),
                           charset='utf8mb4', connect_timeout=5, read_timeout=15,
                           write_timeout=15, autocommit=False)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialize():
    """Create tables without storing raw IDs or uploaded financial rows."""
    private_ref('configuration-check')
    with connection() as conn, conn.cursor() as cursor:
        cursor.execute('''CREATE TABLE IF NOT EXISTS scored_accounts (
            account_hash CHAR(64) PRIMARY KEY,
            display_ref CHAR(10) NOT NULL,
            default_probability DOUBLE NOT NULL,
            risk_category VARCHAR(20) NOT NULL,
            review_priority VARCHAR(20) NOT NULL,
            prediction VARCHAR(20) NOT NULL,
            analyzed_at VARCHAR(40) NOT NULL
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4''')
        cursor.execute('''CREATE TABLE IF NOT EXISTS prediction_history (
            history_id BIGINT AUTO_INCREMENT PRIMARY KEY,
            saved_at VARCHAR(40) NOT NULL,
            source VARCHAR(30) NOT NULL,
            account_ref CHAR(10) NOT NULL,
            default_probability DOUBLE NOT NULL,
            review_priority VARCHAR(20) NOT NULL,
            INDEX history_saved_at (saved_at)
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4''')


def load_accounts():
    with connection() as conn, conn.cursor() as cursor:
        cursor.execute('''SELECT account_hash, display_ref, default_probability,
                          risk_category, review_priority, prediction, analyzed_at
                          FROM scored_accounts''')
        return {row[0]: dict(zip(('account', 'default_probability', 'risk_category',
                                  'review_priority', 'prediction', 'analyzed_at'), row[1:]))
                for row in cursor.fetchall()}


def upsert_accounts(records):
    """One latest score per hashed account key; no source ID is written."""
    if not records:
        return
    rows = [(private_ref(key), private_ref(key)[:10].upper(),
             item['default_probability'], item['risk_category'], item['review_priority'],
             item['prediction'], item['analyzed_at']) for key, item in records.items()]
    with connection() as conn, conn.cursor() as cursor:
        cursor.executemany('''INSERT INTO scored_accounts
            (account_hash, display_ref, default_probability, risk_category,
             review_priority, prediction, analyzed_at) VALUES (%s,%s,%s,%s,%s,%s,%s)
            ON DUPLICATE KEY UPDATE default_probability=VALUES(default_probability),
              risk_category=VALUES(risk_category), review_priority=VALUES(review_priority),
              prediction=VALUES(prediction), analyzed_at=VALUES(analyzed_at)''', rows)


def load_history():
    with connection() as conn, conn.cursor() as cursor:
        cursor.execute('''SELECT saved_at, source, account_ref, default_probability,
                          review_priority FROM prediction_history ORDER BY history_id''')
        return pd.DataFrame(cursor.fetchall(), columns=['saved_at', 'source', 'account',
                                                          'default_probability', 'review_priority'])


def append_history(rows):
    values = [(str(row.saved_at), str(row.source),
               private_ref('id:' + str(row.account))[:10].upper(),
               float(row.default_probability), str(row.review_priority))
              for row in rows.itertuples(index=False)]
    if not values:
        return
    with connection() as conn, conn.cursor() as cursor:
        cursor.executemany('''INSERT INTO prediction_history
            (saved_at, source, account_ref, default_probability, review_priority)
            VALUES (%s,%s,%s,%s,%s)''', values)
