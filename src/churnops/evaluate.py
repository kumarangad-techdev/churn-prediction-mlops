from dataclasses import dataclass

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss


@dataclass(frozen=True)
class CostResult:
    threshold: float
    cost: float


def expected_cost(y_true: np.ndarray, probabilities: np.ndarray, threshold: float,
                  false_negative_cost: float, false_positive_cost: float) -> float:
    predictions = probabilities >= threshold
    false_negatives = ((y_true == 1) & ~predictions).sum()
    false_positives = ((y_true == 0) & predictions).sum()
    return float(false_negatives * false_negative_cost + false_positives * false_positive_cost)


def choose_cost_threshold(y_true: np.ndarray, probabilities: np.ndarray,
                          false_negative_cost: float,
                          false_positive_cost: float) -> CostResult:
    thresholds = np.linspace(0.01, 0.99, 99)
    costs = [
        expected_cost(y_true, probabilities, threshold, false_negative_cost, false_positive_cost)
        for threshold in thresholds
    ]
    index = int(np.argmin(costs))
    return CostResult(float(thresholds[index]), float(costs[index]))


def calibration_summary(y_true: np.ndarray, probabilities: np.ndarray) -> dict:
    fraction_positive, mean_predicted = calibration_curve(y_true, probabilities, n_bins=10)
    return {
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "fraction_positive": fraction_positive.tolist(),
        "mean_predicted": mean_predicted.tolist(),
    }
