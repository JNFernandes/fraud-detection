"""Logistic regression: the simple baseline every fraud model must clearly beat.

Linear, so it needs help that trees don't: missing values filled (a card's first
purchase has no history), and features on the same scale.
"""

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraud_detection.models.common import FraudClassifier


class LogisticModel(FraudClassifier):
    DEFAULTS = {"max_iter": 2000}

    def make_estimator(self):
        return make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            StandardScaler(),
            LogisticRegression(**self.hp),
        )
