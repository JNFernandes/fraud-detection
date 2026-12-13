"""Shared by every model: loading a split, the threshold, metrics, the saved model."""

from abc import abstractmethod
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from mlops_platform.core.interfaces import DataSplits, ModelAdapter
from sklearn import metrics as skm

from fraud_detection.features import FEATURES, LABEL


def load_split(path) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """features, label, and the amount (to count the money a model catches)."""
    df = pd.read_parquet(path)
    return df[FEATURES], df[LABEL], df["amt"]


def best_f1_threshold(y_true: pd.Series, proba: np.ndarray) -> float:
    """The probability cut-off that maximizes F1 (Step 6 replaces it with a cost-based one)."""
    if y_true.sum() == 0:
        return 0.5
    precision, recall, thresholds = skm.precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def classification_metrics(y_true, proba, threshold: float, amount, prefix: str = "") -> dict:
    y_true, amount = np.asarray(y_true), np.asarray(amount)
    alarm = proba >= threshold
    fraud_money = amount[y_true == 1].sum()
    out = {
        "precision": skm.precision_score(y_true, alarm, zero_division=0),
        "recall": skm.recall_score(y_true, alarm, zero_division=0),
        "f1": skm.f1_score(y_true, alarm, zero_division=0),
        "alerts_per_1000_tx": 1000 * alarm.mean(),
        # the business view: what share of the stolen money would have been stopped
        "fraud_amount_caught": amount[alarm & (y_true == 1)].sum() / fraud_money
        if fraud_money
        else 0.0,
    }
    if 0 < y_true.sum() < len(y_true):  # need both classes
        out["pr_auc"] = skm.average_precision_score(y_true, proba)
        out["roc_auc"] = skm.roc_auc_score(y_true, proba)
    return {f"{prefix}{k}": float(v) for k, v in out.items()}


class FraudModel(mlflow.pyfunc.PythonModel):
    """What gets saved and served: features in → fraud probability + alert out."""

    def __init__(self, estimator, features: list[str], threshold: float):
        self.estimator = estimator
        self.features = features
        self.threshold = threshold

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        proba = self.estimator.predict_proba(model_input[self.features])[:, 1]
        return pd.DataFrame(
            {"fraud_probability": proba, "alert": (proba >= self.threshold).astype(int)}
        )


class FraudClassifier(ModelAdapter):
    """Train on train, choose the threshold on validation, report on test.

    Subclasses only say which estimator to build (make_estimator).
    """

    DEFAULTS: dict[str, Any] = {}
    pip_requirements = ["pandas", "scikit-learn"]

    def __init__(self, name: str, params: dict[str, Any] | None = None):
        self.name = name
        self.hp = {**self.DEFAULTS, **(params or {})}

    def params(self) -> dict[str, Any]:
        return {k: v for k, v in self.hp.items() if k != "verbose"}

    @abstractmethod
    def make_estimator(self):
        """A scikit-learn style classifier (fit / predict_proba)."""

    def fit(self, splits: DataSplits) -> None:
        if splits.validation is None:
            raise ValueError(f"{type(self).__name__} needs a validation split")
        X, y, _ = load_split(splits.train)
        self.features = list(X.columns)
        self.estimator = self.make_estimator().fit(X, y)
        Xv, yv, amount_v = load_split(splits.validation)
        proba_v = self.estimator.predict_proba(Xv)[:, 1]
        self.threshold = best_f1_threshold(yv, proba_v)
        self.validation_metrics = classification_metrics(
            yv, proba_v, self.threshold, amount_v, "val_"
        )
        self._input_example = X.head(5)

    def evaluate(self, splits: DataSplits) -> dict[str, float]:
        Xt, yt, amount_t = load_split(splits.test)
        proba = self.estimator.predict_proba(Xt)[:, 1]
        return {
            **classification_metrics(yt, proba, self.threshold, amount_t),
            **self.validation_metrics,
            "threshold": self.threshold,
        }

    def extra_artifacts(self) -> None:
        """Hook for model-specific files (e.g. feature importance)."""

    def log_model(self) -> str:
        self.extra_artifacts()
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=FraudModel(self.estimator, self.features, self.threshold),
            input_example=self._input_example,
            pip_requirements=self.pip_requirements,
        )
        return info.model_uri