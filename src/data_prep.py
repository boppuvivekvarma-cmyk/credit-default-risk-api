"""Read, check, and split the historical UCI dataset."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.settings import DATA_FILE, SEED
from src.settings import INR_PER_TWD

REPAYMENT = [f'PAY_{month}' for month in range(1, 7)]
BILLS = [f'BILL_AMT{month}' for month in range(1, 7)]
PAYMENTS = [f'PAY_AMT{month}' for month in range(1, 7)]
MODEL_COLUMNS = ['LIMIT_BAL'] + REPAYMENT + BILLS + PAYMENTS
MONEY_COLUMNS = ['LIMIT_BAL'] + BILLS + PAYMENTS


def check_values(data, required, require_target):
    """Reject missing, impossible, or non-finite model values."""
    if data[required].isna().any().any() or not np.isfinite(data[required].to_numpy()).all():
        raise ValueError('Model fields must contain finite numbers without blanks.')
    if (data['LIMIT_BAL'] <= 0).any() or (data['LIMIT_BAL'] > 1_000_000_000).any():
        raise ValueError('Credit limits must be positive and at most one billion.')
    if (data[PAYMENTS] < 0).any().any() or (data[PAYMENTS] > 1_000_000_000).any().any():
        raise ValueError('Payment amounts must be between zero and one billion.')
    if (data[BILLS].abs() > 1_000_000_000).any().any():
        raise ValueError('Bill amounts must be within one billion.')
    if not data[REPAYMENT].isin(range(-2, 9)).all().all():
        raise ValueError('Repayment codes must be integers between -2 and 8.')
    if require_target and not data['default'].isin([0, 1]).all():
        raise ValueError('Target must contain only 0 and 1.')


def clean_data(frame, require_target=True):
    """Normalize documented codes and validate the supplied fields."""
    data = frame.rename(columns={'PAY_0': 'PAY_1', 'default payment next month': 'default'}).copy()
    required = MODEL_COLUMNS + (['default'] if require_target else [])
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f'Missing columns: {", ".join(missing)}')
    for column in required:
        data[column] = pd.to_numeric(data[column], errors='raise')
    check_values(data, required, require_target)
    if 'EDUCATION' in data:
        data['EDUCATION'] = data['EDUCATION'].replace({0: 4, 5: 4, 6: 4})
    if 'MARRIAGE' in data:
        data['MARRIAGE'] = data['MARRIAGE'].replace({0: 3})
    return data


def read_customer_csv(upload, amounts_in_inr=False):
    """Read a customer CSV, converting INR inputs to model units when requested."""
    frame = pd.read_csv(upload, dtype={'ID': 'string'})
    if amounts_in_inr:
        for column in MONEY_COLUMNS:
            if column in frame:
                frame[column] = pd.to_numeric(frame[column], errors='raise') / INR_PER_TWD
    data = clean_data(frame, require_target=False)
    if data.empty:
        raise ValueError('The uploaded CSV has no account rows.')
    if 'ID' in data:
        data['ID'] = data['ID'].str.strip()
        if data['ID'].isna().any() or data['ID'].eq('').any():
            raise ValueError('Customer IDs cannot be blank.')
    return data


def lookup_account(data, customer_id):
    """Return exact ID matches while preserving leading zeros."""
    if 'ID' not in data:
        raise ValueError('This CSV has no ID column. Upload a file with an ID heading.')
    requested = str(customer_id).strip()
    if not requested:
        raise ValueError('Enter a Customer ID before searching.')
    if len(requested) > 128 or any(ord(character) < 32 for character in requested):
        raise ValueError('Customer ID contains invalid characters or is too long.')
    if data['ID'].str.fullmatch(r'[0-9]+').all() and not requested.isdecimal():
        raise ValueError('This file uses numeric Customer IDs. Enter digits only.')
    return data.loc[data['ID'].eq(requested)].copy()


def load_data(path=DATA_FILE):
    """Read the converted UCI CSV or explain where to obtain it."""
    if not path.is_file():
        raise SystemExit('Missing data/credit_default.csv. Download the UCI Default of Credit Card Clients workbook and convert its second header row to CSV.')
    data = clean_data(pd.read_csv(path))
    if 'ID' in data and data['ID'].duplicated().any():
        raise ValueError('Dataset IDs must be unique.')
    print(f'Loaded {len(data):,} rows; default rate: {data["default"].mean():.1%}')
    return data


def split_data(data):
    """Make reproducible, stratified 60/20/20 partitions."""
    # The final test rows stay separate until every model and threshold is fixed.
    train_validation, test = train_test_split(
        data, test_size=.20, stratify=data['default'], random_state=SEED)
    train, validation = train_test_split(
        train_validation, test_size=.25, stratify=train_validation['default'], random_state=SEED)
    print(f'Split: train={len(train):,}, validation={len(validation):,}, test={len(test):,}')
    return train, validation, test

