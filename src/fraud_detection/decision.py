"""From a fraud score to a decision, in money.

1. Calibration: a model's score is not a probability. Trained with class weights, a score
   of 0.9 may mean "10 % fraud". An isotonic calibrator, fitted on the validation months,
   maps scores to real frequencies: among transactions scored 0.3, ~30 % are fraud.

2. Decision: alert when the expected loss is bigger than the cost of an alert:

       p(fraud) × amount  >  alert_cost

   A $900 purchase at 2 % risk (expected loss $18) is checked; a $20 purchase at 20 %
   ($4) is not. This needs calibrated probabilities: with raw scores, "p × amount" is
   not a loss in dollars.
"""

import numpy as np
from sklearn.isotonic import IsotonicRegression


class Calibrator:
    """Scores → probabilities, learned on data the model was not trained on."""

    def fit(self, scores: np.ndarray, y: np.ndarray) -> "Calibrator":
        self.isotonic = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.isotonic.fit(scores, y)
        return self

    def __call__(self, scores: np.ndarray) -> np.ndarray:
        return self.isotonic.predict(scores)


def decide(proba: np.ndarray, amount: np.ndarray, alert_cost: float) -> np.ndarray:
    """True = alert (hold the payment and verify with the customer)."""
    return np.asarray(proba) * np.asarray(amount) > alert_cost


def cost_metrics(y, alert, amount, alert_cost: float, prefix: str = "") -> dict:
    """What the decisions cost, in dollars, compared with having no model at all.

    - every alert costs `alert_cost` (a review, an SMS, an annoyed customer)
    - every fraud without an alert costs its amount (the money is gone)
    """
    y, alert, amount = np.asarray(y) == 1, np.asarray(alert, bool), np.asarray(amount)
    missed = amount[y & ~alert].sum()
    alerts = alert_cost * alert.sum()
    without_model = amount[y].sum()  # no alerts: every fraud is lost
    out = {
        "cost": missed + alerts,
        "cost_missed_fraud": missed,
        "cost_alerts": alerts,
        "savings": without_model - (missed + alerts),
        "savings_share": 1 - (missed + alerts) / without_model if without_model else 0.0,
    }
    return {f"{prefix}{k}": float(v) for k, v in out.items()}


def calibration_error(y, proba, bins: int = 10) -> float:
    """Expected calibration error: average gap between predicted and observed fraud rate.

    Bins by predicted probability (quantiles, so each bin has data). 0 = perfectly calibrated.
    """
    y, proba = np.asarray(y, float), np.asarray(proba, float)
    edges = np.unique(np.quantile(proba, np.linspace(0, 1, bins + 1)))
    which = np.clip(np.searchsorted(edges, proba, side="right") - 1, 0, len(edges) - 2)
    gap = 0.0
    for b in range(len(edges) - 1):
        inside = which == b
        if inside.any():
            gap += inside.mean() * abs(proba[inside].mean() - y[inside].mean())
    return float(gap)
