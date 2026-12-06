"""Approximate, readable reasons from the separate logistic explainer."""
import pandas as pd

from src.features import FEATURE_COLUMNS, add_features


def feature_label(name, value):
    """Translate a model feature into a familiar phrase."""
    if name == 'months_delayed':
        return f'Payments were delayed in {int(value)} of six months'
    if name == 'max_delay':
        return f'The highest repayment-delay code was {int(value)}'
    if name == 'avg_utilization':
        return f'Average bill-to-limit ratio was {value:.0%}'
    if name == 'avg_payment_ratio':
        return f'Total payments were {value:.0%} of positive total bills'
    if name == 'LIMIT_BAL':
        return f'Recorded credit limit was {value:,.0f}'
    month = name.split('T')[-1] if name.startswith(('BILL_AMT', 'PAY_AMT')) else name.split('_')[-1]
    kind = 'repayment status' if name.startswith('PAY_') else 'bill' if name.startswith('BILL_') else 'payment'
    return f'Month {month} {kind} was {value:,.0f}'


def reason_group(name):
    """Group related inputs so the officer does not see duplicate reasons."""
    if name.startswith('PAY_') or name in ('max_delay', 'months_delayed'):
        return 'repayment history'
    if name.startswith('BILL_') or name in ('LIMIT_BAL', 'avg_utilization'):
        return 'bill and limit'
    return 'payment amount'


def explain_customer(explainer, customer):
    """Return up to three positive linear contributions, not RF causes."""
    raw = pd.DataFrame([customer])
    engineered = add_features(raw).iloc[0]
    scaled = explainer.named_steps['scaler'].transform(add_features(raw))[0]
    weights = explainer.named_steps['classifier'].coef_[0]
    contributions = list(zip(FEATURE_COLUMNS, scaled * weights))
    positive = sorted((item for item in contributions if item[1] > 0),
                      key=lambda item: item[1], reverse=True)
    reasons, used_groups = [], set()
    for name, _ in positive:
        group = reason_group(name)
        if group not in used_groups:
            reasons.append(feature_label(name, engineered[name]))
            used_groups.add(group)
        if len(reasons) == 3:
            break
    return reasons
