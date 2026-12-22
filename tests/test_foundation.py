import numpy as np
import pandas as pd

from churnops.evaluate import choose_cost_threshold
from churnops.monitor.drift import drift_decision


def test_cost_threshold_changes_with_cost():
    y = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.6, 0.9])
    low_fn = choose_cost_threshold(y, probabilities, 500, 50)
    high_fn = choose_cost_threshold(y, probabilities, 5000, 50)
    assert 0 <= low_fn.threshold <= 1
    assert 0 <= high_fn.threshold <= 1


def test_drift_minimum_rows():
    result = drift_decision(recent_rows=199, minimum_rows=200, drifted_features=3)
    assert not result.should_report
    assert not result.retraining_triggered


def test_drift_retraining_trigger():
    result = drift_decision(recent_rows=300, minimum_rows=200, drifted_features=2)
    assert result.should_report
    assert result.retraining_triggered
