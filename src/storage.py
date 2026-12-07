"""Optional MySQL storage for anonymized demo analyses.

Set MYSQL_URL=mysql+pymysql://user:password@host:3306/database.
The database must exist; this module creates only its two application tables.
"""
import os
import ssl
import tomllib
from contextlib import contextmanager
from hashlib import sha256
import hmac
from pathlib import Path
from urllib.parse import unquote, urlparse

import pandas as pd

from src.dashboard import account_key
from src.data_prep import MODEL_COLUMNS, MONEY_COLUMNS
from src.settings import INR_PER_TWD


INPUT_COLUMNS = [name.lower() + ('_inr' if name in MONEY_COLUMNS else '')
                 for name in MODEL_COLUMNS]


def setting(name):
    """Read server environment first, then a local Git-ignored Streamlit secret."""
    value = os.getenv(name)
    if value:
        return value
    path = Path(__file__).resolve().parents[1] / '.streamlit' / 'secrets.toml'
    if path.is_file():
        return tomllib.loads(path.read_text(encoding='utf-8')).get(name)
    return None


def configured():
    return bool(setting('MYSQL_URL') or all(setting(name) for name in
                ('MYSQL_HOST', 'MYSQL_USER', 'MYSQL_PASSWORD', 'MYSQL_DATABASE')))


def private_ref(value):
    secret = setting('ACCOUNT_HASH_SECRET')
    if not secret or len(secret) < 16:
        raise ValueError('Set ACCOUNT_HASH_SECRET to a private random value of at least 16 characters.')
    return hmac.new(secret.encode('utf-8'), value.encode('utf-8'), sha256).hexdigest()


@contextmanager
def connection():
    import pymysql

    if setting('MYSQL_URL'):
        url = urlparse(setting('MYSQL_URL'))
        if url.scheme not in ('mysql', 'mysql+pymysql') or not url.hostname or not url.path.strip('/'):
            raise ValueError('MYSQL_URL must include a MySQL host and database name.')
        options = dict(host=url.hostname, port=url.port or 3306,
                       user=unquote(url.username or ''), password=unquote(url.password or ''),
                       database=unquote(url.path.lstrip('/')))
    else:
        options = dict(host=setting('MYSQL_HOST'), port=int(setting('MYSQL_PORT') or 3306),
                       user=setting('MYSQL_USER'), password=setting('MYSQL_PASSWORD'),
                       database=setting('MYSQL_DATABASE'))
        if not all(options.values()):
            raise ValueError('Set MYSQL_HOST, MYSQL_USER, MYSQL_PASSWORD and MYSQL_DATABASE.')
    ca_pem = setting('MYSQL_SSL_CA_PEM')
    ca_file = setting('MYSQL_SSL_CA_FILE')
    if ca_pem or ca_file:
        context = ssl.create_default_context(
            cadata=ca_pem.replace('\\n', '\n') if ca_pem else None,
            cafile=ca_file if ca_file else None)
        # FreeDB's MySQL CA omits the authority key identifier on Python 3.14.
        context.verify_flags &= ~ssl.VERIFY_X509_STRICT
        # FreeDB's server certificate lacks sql.freedb.tech in its names.
        # Keep CA chain verification; relax hostname matching only when explicit.
        if setting('MYSQL_SSL_VERIFY_HOSTNAME') == 'false':
            context.check_hostname = False
        options['ssl'] = context
    conn = pymysql.connect(**options,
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
    """Create demo tables; account inputs are stored without raw customer IDs."""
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
        fields = ', '.join(f'{name} DOUBLE NOT NULL' for name in INPUT_COLUMNS)
        cursor.execute(f'''CREATE TABLE IF NOT EXISTS account_inputs (
            account_hash CHAR(64) PRIMARY KEY,
            source VARCHAR(30) NOT NULL,
            analyzed_at VARCHAR(40) NOT NULL,
            {fields}
        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4''')


def load_accounts():
    with connection() as conn, conn.cursor() as cursor:
        cursor.execute('''SELECT account_hash, display_ref, default_probability,
                          risk_category, review_priority, prediction, analyzed_at
                          FROM scored_accounts''')
        return {row[0]: dict(zip(('account', 'default_probability', 'risk_category',
                                  'review_priority', 'prediction', 'analyzed_at'), row[1:]))
                for row in cursor.fetchall()}


def upsert_accounts(records, customers=None, source=None):
    """Atomically save latest scores and their 19 inputs, without raw IDs."""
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
        if customers is not None:
            if source not in ('Manual entry', 'Single CSV', 'CSV ID search', 'CSV upload'):
                raise ValueError('Unknown analysis source.')
            input_rows = []
            for _, customer in customers.iterrows():
                key = account_key(customer)
                values = [float(customer[name]) * (INR_PER_TWD if name in MONEY_COLUMNS else 1)
                          for name in MODEL_COLUMNS]
                input_rows.append((private_ref(key), source, records[key]['analyzed_at'], *values))
            columns = ', '.join(['account_hash', 'source', 'analyzed_at'] + INPUT_COLUMNS)
            placeholders = ', '.join(['%s'] * (3 + len(INPUT_COLUMNS)))
            updates = ', '.join(f'{name}=VALUES({name})' for name in
                                ['source', 'analyzed_at'] + INPUT_COLUMNS)
            cursor.executemany(f'''INSERT INTO account_inputs ({columns})
                VALUES ({placeholders}) ON DUPLICATE KEY UPDATE {updates}''', input_rows)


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
