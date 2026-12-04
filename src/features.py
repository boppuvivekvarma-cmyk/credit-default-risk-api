"""Four transparent features computed from the six-month history."""
import numpy as np

from src.data_prep import BILLS, MODEL_COLUMNS, PAYMENTS, REPAYMENT

FEATURE_COLUMNS = MODEL_COLUMNS + [
    'avg_utilization', 'max_delay', 'months_delayed', 'avg_payment_ratio']


def add_features(frame):
    """Add four row-level features without using future outcomes."""
    data = frame[MODEL_COLUMNS].copy()
    data['avg_utilization'] = data[BILLS].mean(axis=1) / data['LIMIT_BAL']
    data['max_delay'] = data[REPAYMENT].max(axis=1)
    data['months_delayed'] = (data[REPAYMENT] > 0).sum(axis=1)
    bill_total = data[BILLS].sum(axis=1)
    # Zero or negative total bills do not define a useful payment-to-bill ratio.
    data['avg_payment_ratio'] = np.where(
        bill_total > 0, data[PAYMENTS].sum(axis=1) / bill_total.clip(lower=1), 0)
    return data[FEATURE_COLUMNS].replace([np.inf, -np.inf], 0).fillna(0)
