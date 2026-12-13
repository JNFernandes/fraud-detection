"""Models: metrics (incl. money caught), and every candidate trains, calibrates and saves."""

import mlflow
import numpy as np
import pandas as pd
import pytest
from conftest import make_dataset

from fraud_detection.models import (
    FraudModel,
    LightGBMModel,
    LogisticModel,
    classification_metrics,
    load_split,
)


def with_frauds_in_every_split(df: pd.DataFrame) -> pd.DataFrame:
    """Copy card 111's fraud burst into train (June) and test (October), on card 222."""
    burst = df[df.is_fraud == 1]
    copies = []
    for day in ("2020-06-28", "2020-10-03"):
        c = burst.copy()
        c["cc_num"] = 222
        c["trans_date_trans_time"] = day + c.trans_date_trans_time.str[10:]
        c["trans_num"] = c.trans_num + "_" + day
        copies.append(c)
    return pd.concat([df, *copies], ignore_index=True)


def test_metrics_count_the_money_caught():
    y = np.array([0, 1, 1, 0])
    amount = np.array([10.0, 900.0, 100.0, 50.0])
    proba = np.array([0.1, 0.9, 0.2, 0.7])
    alert = proba >= 0.5  # catches the $900 fraud, misses the $100 one
    m = classification_metrics(y, proba, alert, amount)
    assert m["recall"] == 0.5
    assert m["precision"] == 0.5  # 1 of 2 alerts is a fraud
    assert m["fraud_amount_caught"] == pytest.approx(0.9)
    assert m["alerts_per_1000_tx"] == 500


@pytest.mark.parametrize(
    "model",
    [
        LightGBMModel("tiny_lgbm", {"n_estimators": 20, "min_child_samples": 1}),
        LogisticModel("tiny_logistic", {"class_weight": "balanced"}),
    ],
)
def test_every_candidate_trains_and_saves_a_working_model(tmp_path, model):
    splits = make_dataset(tmp_path, with_frauds_in_every_split).run()
    model.fit(splits)
    metrics = model.evaluate(splits)
    expected = {"pr_auc", "recall", "savings", "cost", "calibration_error", "val_savings"}
    assert expected <= metrics.keys()
    assert metrics["recall"] == 1.0  # the copied $900 burst: worth an alert at any risk
    assert metrics["savings"] > 0

    path = tmp_path / "saved"
    mlflow.pyfunc.save_model(
        path,
        python_model=FraudModel(
            model.estimator, model.calibrator, model.features, model.alert_cost
        ),
    )
    X, y, amount = load_split(splits.test)
    out = mlflow.pyfunc.load_model(str(path)).predict(X.assign(amt=amount))
    assert list(out.columns) == ["fraud_probability", "expected_loss", "alert"]
    assert out.fraud_probability.between(0, 1).all()
    assert out.alert[y.to_numpy() == 1].all()
