"""Calibration and the money-based decision."""

import numpy as np
import pytest

from fraud_detection.decision import Calibrator, calibration_error, cost_metrics, decide


def test_decision_weighs_risk_against_amount():
    proba = np.array([0.02, 0.20, 0.02, 0.50])
    amount = np.array([900.0, 20.0, 100.0, 4.0])
    # expected losses: $18, $4, $2, $2 → only the first is worth a $5 alert
    assert decide(proba, amount, alert_cost=5.0).tolist() == [True, False, False, False]


def test_cost_counts_missed_fraud_and_alerts():
    y = np.array([1, 1, 0, 0])
    amount = np.array([900.0, 100.0, 50.0, 10.0])
    alert = np.array([True, False, True, False])  # catches $900, misses $100, 1 false alert
    m = cost_metrics(y, alert, amount, alert_cost=5.0)
    assert m["cost_missed_fraud"] == 100.0
    assert m["cost_alerts"] == 10.0  # 2 alerts x $5
    assert m["cost"] == 110.0
    assert m["savings"] == 1000.0 - 110.0  # vs no model: all $1,000 of fraud lost
    assert m["savings_share"] == pytest.approx(0.89)


def test_calibrator_turns_scores_into_frequencies():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0, 0.2, 20_000)
    y = rng.random(20_000) < true_p
    inflated = np.sqrt(true_p)  # a model that ranks well but is over-confident
    calibrator = Calibrator().fit(inflated, y)
    assert calibration_error(y, inflated) > 0.1
    assert calibration_error(y, calibrator(inflated)) < 0.01
    # calibration keeps the ranking: higher score → never a lower probability
    order = np.argsort(inflated)
    assert np.all(np.diff(calibrator(inflated)[order]) >= 0)


def test_calibration_error_is_zero_when_probabilities_are_right():
    proba = np.repeat([0.1, 0.5], 1000)
    y = np.concatenate([np.arange(1000) < 100, np.arange(1000) < 500])
    assert calibration_error(y, proba) == pytest.approx(0.0)
