"""API: one transaction in → decision + reasons, and the card's state moves on."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from mlops_platform.serving.metrics import InferenceLog

from fraud_detection import api
from fraud_detection.online import OnlineFeatureStore

CARD = 111


class FakeChampion:
    """Stands in for the MLflow model: alerts on big amounts, and records what it saw."""

    def __init__(self):
        self.seen: list[pd.DataFrame] = []

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        self.seen.append(df)
        p = (df.amt > 500).astype(float) * 0.8 + 0.01
        return pd.DataFrame(
            {"fraud_probability": p, "expected_loss": p * df.amt, "alert": (p * df.amt > 5)}
        )

    def unwrap_python_model(self):
        return self

    def explain(self, df: pd.DataFrame) -> list[list[dict]]:
        return [
            [{"reason": f"amount {r.amt_vs_median:.1f}x this card's usual"}]
            for r in df.itertuples()
        ]


@pytest.fixture
def client(dataset, monkeypatch, tmp_path):
    dataset.ingest()
    store = OnlineFeatureStore.from_history(dataset.transactions)
    model = FakeChampion()
    monkeypatch.setitem(api.state, "store", store)
    monkeypatch.setattr(api.holder, "model", model)
    monkeypatch.setattr(api.holder, "version", "7")
    monkeypatch.setattr(api, "inference_log", InferenceLog(tmp_path / "inference.csv"))
    c = TestClient(api.app)  # without `with`: startup (loading the real data) is skipped
    c.model = model
    return c


def tx(trans_num: str, minute: int, amt: float, category: str = "shopping_net") -> dict:
    return {
        "trans_num": trans_num,
        "cc_num": CARD,
        "time": f"2020-12-01T23:{minute:02d}:00",
        "amt": amt,
        "category": category,
        "merchant": "fraud_Electronics",
    }


def test_small_purchase_is_approved(client):
    r = client.post("/transactions", json=tx("a", 40, 12.0))
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == "approve" and body["reasons"] == []
    assert body["model_version"] == "7"


def test_big_purchase_is_held_with_reasons(client):
    body = client.post("/transactions", json=tx("b", 52, 940.0)).json()
    assert body["decision"] == "verify"
    assert body["expected_loss"] > 5
    assert body["reasons"] and "x this card's usual" in body["reasons"][0]


def test_each_purchase_updates_the_card(client):
    client.post("/transactions", json=tx("a", 40, 12.0))
    client.post("/transactions", json=tx("b", 52, 940.0))
    first, second = client.model.seen
    assert second.tx_count_1h[0] == first.tx_count_1h[0] + 1  # sees the 23:40 purchase
    assert second.hours_since_prev[0] == pytest.approx(12 / 60)
    assert client.get(f"/cards/{CARD}").json()["purchases_last_24h"] >= 2


def test_bad_transactions_are_refused(client):
    client.post("/transactions", json=tx("a", 40, 12.0))
    assert client.post("/transactions", json=tx("a", 41, 12.0)).status_code == 409  # duplicate
    assert client.post("/transactions", json=tx("c", 30, 12.0)).status_code == 409  # in the past
    assert client.post("/transactions", json=tx("d", 45, 12.0, "crypto")).status_code == 422
    assert client.post("/transactions", json=tx("e", 45, -3.0)).status_code == 422


def test_every_decision_is_logged(client):
    client.post("/transactions", json=tx("a", 40, 12.0))
    client.post("/transactions", json=tx("b", 52, 940.0))
    logged = pd.read_csv(api.inference_log.path)
    assert len(logged) == 2
    assert {"trans_num", "amt_vs_median", "prediction", "alert", "model_version"} <= set(logged)
    assert 'predict_requests_total{status="ok"}' in client.get("/metrics/").text
