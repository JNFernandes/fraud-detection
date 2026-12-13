"""LightGBM: gradient-boosted trees on the 29 behaviour features."""

import lightgbm as lgb
import mlflow
import pandas as pd

from fraud_detection.models.common import FraudClassifier


class LightGBMModel(FraudClassifier):
    DEFAULTS = {
        "n_estimators": 400,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "random_state": 42,
        "verbose": -1,
    }
    pip_requirements = ["lightgbm", "pandas", "scikit-learn"]

    def make_estimator(self):
        return lgb.LGBMClassifier(**self.hp)

    def extra_artifacts(self) -> None:
        importance = pd.Series(
            self.estimator.booster_.feature_importance("gain"), index=self.features
        ).sort_values(ascending=False)
        mlflow.log_dict(importance.round(1).to_dict(), "feature_importance.json")
