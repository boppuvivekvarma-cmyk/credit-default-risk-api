"""Session-only dashboard records; never alter the trained model's inputs."""
from hashlib import sha256

import pandas as pd

from src.data_prep import MODEL_COLUMNS


RISK_BANDS = {'Routine review': 'Low risk', 'Manual review': 'Medium risk',
              'Priority review': 'High risk'}


def account_key(customer):
    """Deduplicate by supplied ID, or by identical model inputs if ID is absent."""
    identifier = str(customer.get('ID', '')).strip()
    if identifier and identifier.lower() not in ('nan', '<na>'):
        return 'id:' + identifier
    values = '|'.join(str(customer[column]) for column in MODEL_COLUMNS)
    return 'features:' + sha256(values.encode('utf-8')).hexdigest()


def add_predictions(records, customers, probabilities, priorities, threshold, timestamp):
    """Return an updated collection with one latest result per account key."""
    updated = records.copy()
    for (_, customer), probability, priority in zip(customers.iterrows(), probabilities, priorities):
        key = account_key(customer)
        result = {'account': sha256(key.encode('utf-8')).hexdigest()[:10].upper(),
                  'default_probability': float(probability),
                  'risk_category': RISK_BANDS[priority],
                  'review_priority': priority,
                  'prediction': 'Default flagged' if probability >= threshold else 'Not flagged',
                  'analyzed_at': timestamp}
        if key in updated and all(updated[key][field] == result[field] for field in
                                  ('default_probability', 'risk_category', 'review_priority', 'prediction')):
            continue
        updated[key] = result
    return updated


def dashboard_counts(records):
    """Calculate six KPIs from successful session predictions only."""
    rows = list(records.values())
    return {'total': len(rows),
            'high': sum(row['risk_category'] == 'High risk' for row in rows),
            'medium': sum(row['risk_category'] == 'Medium risk' for row in rows),
            'low': sum(row['risk_category'] == 'Low risk' for row in rows),
            'defaults': sum(row['prediction'] == 'Default flagged' for row in rows),
            'exposure': None}


def dashboard_frame(records):
    """Make the dashboard table from non-identifying prediction metadata."""
    return pd.DataFrame(records.values(), columns=['account', 'default_probability',
                                                    'risk_category', 'prediction',
                                                    'review_priority', 'analyzed_at'])
