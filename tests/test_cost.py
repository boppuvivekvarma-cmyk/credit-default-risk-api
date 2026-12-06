"""Hand-check the small cost and decision examples."""
import numpy as np

from src.cost import counts, expected_loss, total_cost, zone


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

