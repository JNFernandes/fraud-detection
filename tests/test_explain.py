"""Explanations: SHAP values add up to the score, and the reasons make sense."""

import numpy as np
import pandas as pd
import pytest
from conftest import make_dataset
from test_models import with_frauds_in_every_split

from fraud_detection.explain import BASE, contributions, describe, global_importance, reasons
from fraud_detection.models import FraudModel, LightGBMModel, LogisticModel, load_split


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("explain")
    splits = make_dataset(tmp, with_frauds_in_every_split).run()
    models = {
        "lightgbm": LightGBMModel("lgbm", {"n_estimators": 30, "min_child_samples": 1}),
        "logistic": LogisticModel("logistic", {"class_weight": "balanced"}),
    }
    for m in models.values():
        m.fit(splits)
    return models, splits


@pytest.mark.parametrize("name", ["lightgbm", "logistic"])
def test_contributions_add_up_to_the_raw_score(trained, name):
    models, splits = trained
    model = models[name]
    X, _, _ = load_split(splits.test)
    contrib = contributions(model.estimator, X)
    total = contrib.sum(axis=1).to_numpy()  # base value + every feature
    proba = model.estimator.predict_proba(X)[:, 1]
    np.testing.assert_allclose(1 / (1 + np.exp(-total)), proba, rtol=1e-6, atol=1e-9)


def test_fraud_burst_is_explained_by_its_amount(trained):
    models, splits = trained
    X, y, amount = load_split(splits.test)
    saved = models["lightgbm"]
    model = FraudModel(saved.estimator, saved.calibrator, saved.features, saved.alert_cost)
    explained = model.explain(X[y == 1].assign(amt=amount[y == 1]))
    top = {r["feature"] for why in explained for r in why}
    assert top & {"amt_vs_median", "amt_zscore", "log_amt", "spent_24h_vs_usual"}
    assert all(len(why) <= 3 for why in explained)
    assert all(r["impact"] > 0 for why in explained for r in why)


def test_global_importance_ranks_features():
    contrib = pd.DataFrame({"a": [1.0, -3.0], "b": [0.5, 0.5], BASE: [-4.0, -4.0]})
    assert global_importance(contrib).to_dict() == {"a": 2.0, "b": 0.5}


def test_reasons_keep_only_what_pushes_towards_fraud():
    features = pd.Series({"amt_vs_median": 21.0, "hours_since_prev": 0.2, "is_night": 0})
    contrib = pd.Series({"amt_vs_median": 2.5, "hours_since_prev": 0.8, "is_night": -0.3})
    assert [r["reason"] for r in reasons(features, contrib)] == [
        "amount 21.0x this card's usual",
        "12 min after the previous purchase",
    ]


@pytest.mark.parametrize(
    ("feature", "value", "text"),
    [
        ("log_amt", np.log1p(940.0), "amount $940"),
        ("hours_since_prev", 3.5, "3.5 h after the previous purchase"),
        ("new_category", 1, "first purchase ever in this category"),
        ("cat_shopping_net", 1, "category: shopping net"),
        ("amt_vs_median", np.nan, "first purchase on this card (no history yet)"),
        ("is_night", 1, "at night (22:00-04:00)"),
    ],
)
def test_reasons_read_like_an_analyst_note(feature, value, text):
    assert describe(feature, value) == text
