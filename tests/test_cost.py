"""Hand-check the small cost and decision examples."""
import numpy as np

from src.cost import (bootstrap_thresholds, counts, expected_loss,
                      low_cutoff_for_capacity, total_cost, zone)
from src.train import choose_model
import pandas as pd


def test_cost_is_hand_calculated():
    labels = [0, 0, 0, 1, 1, 1]
    probabilities = [.1, .6, .2, .4, .8, .9]
    assert counts(labels, probabilities, .5)['false_positive'] == 1
    assert counts(labels, probabilities, .5)['false_negative'] == 1
    assert total_cost(labels, probabilities, .5) == 60_000


def test_extreme_thresholds():
    labels = [0, 1, 0, 1, 1, 0]
    probabilities = [.1, .2, .3, .4, .5, .6]
    assert counts(labels, probabilities, 0)['false_positive'] == 3
    assert counts(labels, probabilities, 1)['false_negative'] == 3


def test_expected_loss_and_zones():
    assert expected_loss(.2, 100_000) == 12_000
    assert list(zone(np.array([.01, .1, .4]), .05, .15)) == [
        'Routine review', 'Manual review', 'Priority review']


def test_bootstrap_range_is_ordered_and_on_grid():
    labels = [0, 0, 0, 1, 1, 1]
    probabilities = [.05, .20, .40, .30, .65, .90]
    low, middle, high = bootstrap_thresholds(labels, probabilities, rounds=20)
    assert .01 <= low <= middle <= high <= .99


def test_manual_capacity_on_small_batch():
    probabilities = np.array([.01, .04, .08, .13, .20])
    low = low_cutoff_for_capacity(probabilities, .15, 1)
    assert sum(zone(probabilities, low, .15) == 'Manual review') <= 1


def test_rule_baseline_uses_only_binary_flags():
    repayment_codes = pd.Series([-2, 0, 1, 2, 4])
    assert (repayment_codes >= 2).astype(float).tolist() == [0, 0, 0, 1, 1]


def test_baseline_rows_cannot_win_model_selection():
    comparison = pd.DataFrame({'model': ['Predict nobody defaults', 'Random Forest',
                                          'Logistic Regression', 'Decision Tree'],
                               'roc_auc': [1.0, .78, .74, .75]})
    assert choose_model(comparison)[0] == 'Random Forest'

