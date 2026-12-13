"""Shared by every model: loading a split, metrics, the saved model, the base adapter."""

from abc import abstractmethod
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from mlops_platform.core.interfaces import DataSplits, ModelAdapter
from sklearn import metrics as skm

from fraud_detection.config import FraudConfig
from fraud_detection.decision import Calibrator, calibration_error, cost_metrics, decide
from fraud_detection.features import FEATURES, LABEL

AMOUNT = "amt"  # needed at prediction time too: the decision is in dollars


def load_split(path) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """features, label, amount."""
    df = pd.read_parquet(path)
    return df[FEATURES], df[LABEL], df[AMOUNT]


def classification_metrics(y_true, proba, alert, amount, prefix: str = "") -> dict:
    """How good the scores are (PR-AUC, calibration) and the alerts (recall, precision)."""
    y_true, alert, amount = np.asarray(y_true), np.asarray(alert, bool), np.asarray(amount)
    fraud_money = amount[y_true == 1].sum()
    out = {
        "precision": skm.precision_score(y_true, alert, zero_division=0),
        "recall": skm.recall_score(y_true, alert, zero_division=0),
        "f1": skm.f1_score(y_true, alert, zero_division=0),
        "alerts_per_1000_tx": 1000 * alert.mean(),
        "fraud_amount_caught": amount[alert & (y_true == 1)].sum() / fraud_money
        if fraud_money
        else 0.0,
        "brier": skm.brier_score_loss(y_true, proba),
        "calibration_error": calibration_error(y_true, proba),
    }
    if 0 < y_true.sum() < len(y_true):  # need both classes
        out["pr_auc"] = skm.average_precision_score(y_true, proba)
        out["roc_auc"] = skm.roc_auc_score(y_true, proba)
    return {f"{prefix}{k}": float(v) for k, v in out.items()}


class FraudModel(mlflow.pyfunc.PythonModel):
    """What gets saved and served: features + amount in → probability, expected loss, alert."""

    def __init__(self, estimator, calibrator, features: list[str], alert_cost: float):
        self.estimator = estimator
        self.calibrator = calibrator
        self.features = features
        self.alert_cost = alert_cost

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        score = self.estimator.predict_proba(model_input[self.features])[:, 1]
        proba = self.calibrator(score)
        amount = model_input[AMOUNT].to_numpy()
        return pd.DataFrame(
            {
                "fraud_probability": proba,
                "expected_loss": proba * amount,
                "alert": decide(proba, amount, self.alert_cost).astype(int),
            }
        )


class FraudClassifier(ModelAdapter):
    """Train on train → calibrate on validation → decide in dollars → report on test.

    Subclasses only say which estimator to build (make_estimator).
    """

    DEFAULTS: dict[str, Any] = {}
    pip_requirements = ["pandas", "scikit-learn"]

    def __init__(
        self, name: str, params: dict[str, Any] | None = None, alert_cost: float | None = None
    ):
        self.name = name
        self.hp = {**self.DEFAULTS, **(params or {})}
        self.alert_cost = FraudConfig().alert_cost if alert_cost is None else alert_cost

    def params(self) -> dict[str, Any]:
        hp = {k: v for k, v in self.hp.items() if k != "verbose"}
        return {**hp, "alert_cost": self.alert_cost, "calibration": "isotonic"}

    @abstractmethod
    def make_estimator(self):
        """A scikit-learn style classifier (fit / predict_proba)."""

    def _scores(self, X) -> np.ndarray:
        return self.estimator.predict_proba(X)[:, 1]

    def fit(self, splits: DataSplits) -> None:
        if splits.validation is None:
            raise ValueError(f"{type(self).__name__} needs a validation split")
        X, y, amount = load_split(splits.train)
        self.features = list(X.columns)
        self.estimator = self.make_estimator().fit(X, y)

        # Calibrate on months the model never trained on
        Xv, yv, amount_v = load_split(splits.validation)
        score_v = self._scores(Xv)
        self.calibrator = Calibrator().fit(score_v, yv.to_numpy())
        proba_v = self.calibrator(score_v)
        alert_v = decide(proba_v, amount_v, self.alert_cost)
        self.validation_metrics = {
            **classification_metrics(yv, proba_v, alert_v, amount_v, "val_"),
            **cost_metrics(yv, alert_v, amount_v, self.alert_cost, "val_"),
            "val_calibration_error_raw": calibration_error(yv, score_v),
        }
        self._input_example = X.head(5).assign(**{AMOUNT: amount.head(5).to_numpy()})

    def evaluate(self, splits: DataSplits) -> dict[str, float]:
        """Test months only: the honest estimate, in model terms AND in dollars."""
        Xt, yt, amount_t = load_split(splits.test)
        score = self._scores(Xt)
        proba = self.calibrator(score)
        alert = decide(proba, amount_t, self.alert_cost)
        return {
            **classification_metrics(yt, proba, alert, amount_t),
            **cost_metrics(yt, alert, amount_t, self.alert_cost),
            "calibration_error_raw": calibration_error(yt, score),  # before calibrating
            **self.validation_metrics,
        }

    def extra_artifacts(self) -> None:
        """Hook for model-specific files (e.g. feature importance)."""

    def log_model(self) -> str:
        self.extra_artifacts()
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=FraudModel(
                self.estimator, self.calibrator, self.features, self.alert_cost
            ),
            input_example=self._input_example,
            pip_requirements=self.pip_requirements,
        )
        return info.model_uri