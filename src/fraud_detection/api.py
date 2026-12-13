"""Real-time fraud scoring API: one transaction in → approve or verify, with the reasons.

Run:     uv run uvicorn fraud_detection.api:app --port 8000
Docker:  docker compose up --build   (serves the model exported to models/champion)
Docs:    http://127.0.0.1:8000/docs

For every POST /transactions:
  1. the card's state gives the 29 features (online.py, same values as training)
  2. the @champion gives a calibrated probability, the expected loss and the decision
  3. if it says "verify", SHAP gives the reasons an analyst / the customer will see
  4. the transaction joins the card's history (the next purchase sees it)

The state starts from the history before LIVE_FROM (default: the start of the test
months), so the test months can be replayed as if they were happening now.
"""

import asyncio
import datetime as dt
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlops_platform.config import settings
from mlops_platform.serving.app import ChampionHolder
from mlops_platform.serving.metrics import LATENCY, PREDICTIONS, REQUESTS, ROWS, InferenceLog
from prometheus_client import make_asgi_app
from pydantic import BaseModel, Field

from fraud_detection.config import FraudConfig
from fraud_detection.dataset import SparkovDataset
from fraud_detection.features import CATEGORIES
from fraud_detection.online import OnlineFeatureStore, RejectedTransaction
from fraud_detection.pipeline import MODEL_NAME

log = logging.getLogger("fraud_detection.api")

LIVE_FROM = pd.Timestamp(os.environ.get("FRAUD_LIVE_FROM", str(FraudConfig().validation_end)))


class ExportedModel(ChampionHolder):
    """Serves a model exported to a folder (see export.py), without the registry.

    Used in Docker. Same interface as ChampionHolder, so the endpoints don't change.
    """

    def __init__(self, path: Path):
        super().__init__(MODEL_NAME)
        self.path = path

    def refresh(self, force: bool = False) -> bool:
        if self.model is not None and not force:
            return False  # an exported model never changes: export again to update
        self.model = mlflow.pyfunc.load_model(str(self.path))
        self.version = (self.path / "VERSION").read_text().strip()
        self.uri = str(self.path)
        self.loaded_at = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        log.info("Serving exported %s v%s (%s)", MODEL_NAME, self.version, self.path)
        return True


# FRAUD_MODEL_DIR set (Docker) → the exported model; otherwise the registry's @champion
model_dir = os.environ.get("FRAUD_MODEL_DIR")
holder = ExportedModel(Path(model_dir)) if model_dir else ChampionHolder(MODEL_NAME)
inference_log = InferenceLog(settings.monitoring_dir / MODEL_NAME / "inference.csv")
state: dict[str, OnlineFeatureStore] = {}


def load_store() -> OnlineFeatureStore:
    dataset = SparkovDataset()
    dataset.ingest()
    dataset.validate()
    store = OnlineFeatureStore.from_history(dataset.transactions, until=LIVE_FROM)
    log.info("Card states ready: %d cards, history until %s", len(store.cards), LIVE_FROM)
    return store


async def watch_champion(every: int) -> None:
    """Background loop: picks up a newly promoted champion without restarting the API."""
    while True:
        await asyncio.sleep(every)
        try:
            await asyncio.to_thread(holder.refresh)
        except Exception:
            log.exception("Champion check failed, keeping the current model")


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["store"] = await asyncio.to_thread(load_store)
    try:
        await asyncio.to_thread(holder.refresh, True)
    except Exception:
        log.exception("No champion available at startup; API starts without a model")
    watcher = asyncio.create_task(watch_champion(settings.serve_reload_seconds))
    yield
    watcher.cancel()


app = FastAPI(title="Fraud detection: real-time scoring API", lifespan=lifespan)
app.mount("/metrics", make_asgi_app())  # Prometheus scrapes this


class Transaction(BaseModel):
    trans_num: str = Field(..., examples=["a1b2c3"])
    cc_num: int = Field(..., examples=[2703186189652095])
    time: dt.datetime = Field(..., examples=["2020-12-01T23:52:00"])
    amt: float = Field(..., gt=0, examples=[940.0])
    category: Literal[tuple(CATEGORIES)] = Field(..., examples=["shopping_net"])
    merchant: str = Field(..., examples=["fraud_Kilback LLC"])


class Decision(BaseModel):
    trans_num: str
    decision: Literal["approve", "verify"]  # verify = hold and confirm with the customer
    fraud_probability: float
    expected_loss: float  # probability x amount, in dollars
    reasons: list[str]  # why it was held (empty when approved)
    model_version: str


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "cards_ready": "store" in state,
        "model_loaded": holder.model is not None,
        "live_from": str(LIVE_FROM),
    }


@app.get("/model")
def model_info() -> dict:
    return {
        "model_name": holder.model_name,
        "version": holder.version,
        "uri": holder.uri,
        "loaded_at": holder.loaded_at,
    }


@app.get("/cards/{cc_num}")
def card(cc_num: int) -> dict:
    """What the API currently knows about a card (its state, not its transactions)."""
    if "store" not in state or cc_num not in state["store"].cards:
        raise HTTPException(404, f"Unknown card {cc_num}")
    s = state["store"].cards[cc_num]
    return {
        "purchases": s.n,
        "usual_amount": round(s.median(), 2),
        "last_purchase": str(s.last_time),
        "purchases_last_24h": len(s.recent),
        "categories_used": sorted(s.categories),
    }


@app.post("/transactions", response_model=Decision)
def score(tx: Transaction) -> Decision:
    if "store" not in state:
        REQUESTS.labels(status="unavailable").inc()
        raise HTTPException(503, "Card states are still loading")
    store = state["store"]
    t = tx.model_dump()
    t["time"] = pd.Timestamp(t["time"])
    with LATENCY.time(), store.lock:  # one card's purchases must be scored in order
        try:
            store.check(t)
        except RejectedTransaction as e:
            REQUESTS.labels(status="rejected").inc()
            raise HTTPException(409, str(e)) from e
        row = store.frame(t)
        out, version = holder.predict(row)  # raises 503 if no model: the state is untouched
        alert = bool(out.alert.iloc[0])
        why = holder.model.unwrap_python_model().explain(row)[0] if alert else []
        store.update(t)

    REQUESTS.labels(status="ok").inc()
    ROWS.labels(model_version=version).inc()
    PREDICTIONS.labels(prediction="verify" if alert else "approve").inc()
    logged = row.assign(trans_num=tx.trans_num, cc_num=tx.cc_num, time=t["time"], alert=alert)
    inference_log.append(logged, out.fraud_probability.round(5).tolist(), version)

    return Decision(
        trans_num=tx.trans_num,
        decision="verify" if alert else "approve",
        fraud_probability=round(float(out.fraud_probability.iloc[0]), 4),
        expected_loss=round(float(out.expected_loss.iloc[0]), 2),
        reasons=[r["reason"] for r in why],
        model_version=version,
    )


@app.post("/reload")
def reload() -> dict:
    """Force-reload the champion now (instead of waiting for the background check)."""
    try:
        changed = holder.refresh(force=True)
    except Exception as e:
        raise HTTPException(503, f"Could not load champion: {e}") from e
    return {"reloaded": changed, "version": holder.version}
