"""Explicit confusion counts and assumed cost calculations."""
import numpy as np
import pandas as pd

from src.data_prep import MODEL_COLUMNS
from src.settings import COST_FALSE_NEGATIVE, COST_FALSE_POSITIVE, LOSS_GIVEN_DEFAULT, SEED


def counts(labels, probabilities, threshold):
    """Count true/false decisions at one probability threshold."""
    actual = np.asarray(labels, dtype=int)
    predicted = np.asarray(probabilities) >= threshold
    return {
        'true_positive': int(np.sum(predicted & (actual == 1))),
        'false_positive': int(np.sum(predicted & (actual == 0))),
        'true_negative': int(np.sum(~predicted & (actual == 0))),
        'false_negative': int(np.sum(~predicted & (actual == 1))),
    }


def total_cost(labels, probabilities, threshold, cost_fp=COST_FALSE_POSITIVE,
               cost_fn=COST_FALSE_NEGATIVE):
    """Apply the assumed FP and FN costs to one threshold."""
    result = counts(labels, probabilities, threshold)
    return result['false_positive'] * cost_fp + result['false_negative'] * cost_fn


def threshold_table(labels, probabilities, cost_fp=COST_FALSE_POSITIVE,
                    cost_fn=COST_FALSE_NEGATIVE):
    """Measure threshold tradeoffs using validation labels only."""
    rows = []
    for step in range(1, 100):
        threshold = step / 100
        row = counts(labels, probabilities, threshold)
        positives = row['true_positive'] + row['false_negative']
        negatives = row['true_negative'] + row['false_positive']
        row['threshold'] = threshold
        row['recall'] = row['true_positive'] / positives if positives else 0
        row['false_alarm_rate'] = row['false_positive'] / negatives if negatives else 0
        row['total_cost'] = row['false_positive'] * cost_fp + row['false_negative'] * cost_fn
        rows.append(row)
    return pd.DataFrame(rows)


def best_threshold(table):
    """Choose the cheapest validation threshold, breaking ties upward."""
    cheapest = table[table['total_cost'] == table['total_cost'].min()]
    return float(cheapest['threshold'].max())


def expected_loss(probability, credit_limit, lgd=LOSS_GIVEN_DEFAULT):
    """Estimate PD × LGD × EAD with EAD set to credit limit."""
    return np.asarray(probability) * lgd * np.asarray(credit_limit)


def zone(probability, low_threshold, high_threshold):
    """Assign review priority without making a lending decision."""
    values = np.asarray(probability)
    return np.where(values < low_threshold, 'Routine review',
                    np.where(values < high_threshold, 'Manual review', 'Priority review'))


def score_batch(model, data, low_threshold, high_threshold):
    """Score uploaded rows and retain their source CSV row numbers."""
    result = data.copy()
    result.insert(0, 'CSV row', range(2, len(result) + 2))
    result['default_probability'] = model.predict_proba(result[MODEL_COLUMNS])[:, 1]
    result['review_priority'] = zone(result['default_probability'], low_threshold, high_threshold)
    result['expected_loss'] = expected_loss(result['default_probability'], result['LIMIT_BAL'])
    return result


def sensitivity_table(labels, probabilities, cost_fp=COST_FALSE_POSITIVE):
    """Show how the optimal threshold changes across FN/FP ratios."""
    rows = []
    for ratio in (1, 2, 5, 10, 20):
        table = threshold_table(labels, probabilities, cost_fp, cost_fp * ratio)
        threshold = best_threshold(table)
        rows.append({'FN_to_FP_ratio': ratio, 'best_threshold': threshold,
                     'validation_cost': int(table['total_cost'].min())})
    return pd.DataFrame(rows)


def bootstrap_thresholds(labels, probabilities, rounds=200):
    """Resample validation rows to measure variation in the best cutoff."""
    rng = np.random.default_rng(SEED)
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities)
    best = []
    for _ in range(rounds):
        pick = rng.integers(0, len(labels), len(labels))
        table = threshold_table(labels[pick], probabilities[pick])
        best.append(best_threshold(table))
    return np.percentile(best, [5, 50, 95])


def low_cutoff_for_capacity(probabilities, high_threshold, capacity):
    """Raise the routine cutoff until manual reviews fit the limit."""
    values = np.asarray(probabilities)
    low = 0.0
    while low < high_threshold:
        manual = np.sum((values >= low) & (values < high_threshold))
        if manual <= capacity:
            return low
        low = round(low + 0.01, 2)
    return high_threshold
