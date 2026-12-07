"""Readable SHAP contributions from the saved Random Forest."""
import pandas as pd

from src.features import FEATURE_COLUMNS, add_features
from src.settings import INR_PER_TWD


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
        return f'Recorded credit limit was approximately ₹{value * INR_PER_TWD:,.0f}'
    month = name.split('T')[-1] if name.startswith(('BILL_AMT', 'PAY_AMT')) else name.split('_')[-1]
    if name.startswith('PAY_'):
        status = (f'{int(value)} months delayed' if value > 0 else
                  'paid on time' if value == -1 else
                  'no card spending recorded' if value == -2 else
                  'a revolving balance with no recorded delay')
        return f'Month {month} repayment was {status}'
    kind = 'repayment status' if name.startswith('PAY_') else 'bill' if name.startswith('BILL_') else 'payment'
    return f'Month {month} {kind} was approximately ₹{value * INR_PER_TWD:,.0f}'


def reason_group(name):
    """Group related inputs so the officer does not see duplicate reasons."""
    if name.startswith('PAY_') or name in ('max_delay', 'months_delayed'):
        return 'repayment history'
    if name.startswith('BILL_') or name in ('LIMIT_BAL', 'avg_utilization'):
        return 'bill and limit'
    return 'payment amount'


def explain_customer(model, customer, explainer):
    """Return three distinct model contributions for one account."""
    raw = pd.DataFrame([customer])
    engineered = add_features(raw)
    scaled = model.named_steps['scaler'].transform(engineered)
    contributions = explainer.shap_values(scaled)[0, :, 1]
    ranked = sorted(zip(FEATURE_COLUMNS, contributions),
                    key=lambda item: abs(item[1]), reverse=True)
    reasons, used_groups = [], set()
    for name, impact in ranked:
        group = reason_group(name)
        if group not in used_groups:
            reasons.append((feature_label(name, engineered.iloc[0][name]), float(impact)))
            used_groups.add(group)
        if len(reasons) == 3:
            break
    return reasons
