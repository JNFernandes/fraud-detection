<p align="center">
  <img src="docs/images/banner.svg" alt="Fraud detection: approve or verify, in 13 milliseconds" width="100%">
</p>

<p align="center">
  <a href="https://github.com/JNFernandes/fraud-detection/actions/workflows/ci.yml"><img src="https://github.com/JNFernandes/fraud-detection/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/LightGBM-9ACD32" alt="LightGBM">
  <img src="https://img.shields.io/badge/SHAP-explanations-7B61D9" alt="SHAP">
  <img src="https://img.shields.io/badge/MLflow-3-0194E2?logo=mlflow&logoColor=white" alt="MLflow 3">
  <img src="https://img.shields.io/badge/Prefect-3-024DFD?logo=prefect&logoColor=white" alt="Prefect 3">
  <img src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/uv-managed-DE5FE9?logo=uv&logoColor=white" alt="uv">
</p>

<p align="center">
  <b>Real-time card fraud detection: one payment in, approve or verify out, with the reasons.</b><br>
  Per-card behaviour features, calibrated probabilities, decisions weighed in dollars,<br>
  a skew-free online feature store, and monitoring that knows labels arrive weeks late.
</p>

---

## Overview

For every card payment, the system answers one question in milliseconds: **is it worth holding this payment to check with the customer?** It answers in **money**. A check costs $5, a missed fraud costs its full amount, and the model weighs one against the other for every transaction.

This is **Phase 2** of an ML engineering series, built on my [MLOps platform](https://github.com/JNFernandes/mlops-platform) like [Phase 1, predictive maintenance](https://github.com/JNFernandes/predictive-maintenance). It implements the platform's `BaseDataset` and `ModelAdapter` contracts. From the platform it reuses tracking, the registry and champion/challenger gate (now comparing models on the same test month), Prefect pipelines, serving and drift detection.

<table>
<tr>
<td width="33%" valign="top">

**💵 Decides in dollars**<br>
Holds a payment when **probability × amount > $5**. On the test months the champion saves **$480k** compared with having no model.

</td>
<td width="33%" valign="top">

**⚡ Real time**<br>
Each card keeps a small state, so scoring takes **13 ms** (p50). A test checks that the live features equal the training features, row by row.

</td>
<td width="33%" valign="top">

**🗣️ Explains itself**<br>
Every hold comes with its reasons: *"amount 20.9x this card's usual · 12 min after the previous purchase · first purchase in this category"*.

</td>
</tr>
</table>

---

## The data

**Sparkov credit card transactions** (simulated, realistic): **1,852,394** transactions from **999 cards**, Jan 2019 → Dec 2020, with **9,651 frauds (0.52 %)**. Names, addresses and jobs are dropped on load. They're personal data with no fraud signal, and the card number is only used as the key to a card's history.

What the exploration found (`notebooks/01_explore.ipynb`):

| Finding | Consequence |
|---|---|
| Fraud amounts are **8.7x the card's usual** (median), vs 1.0x for normal purchases | compare every amount with the card's own past |
| Fraud comes **3x faster** after the previous purchase (1.4 h vs 4.4 h) | time since the previous purchase, purchases in the last hour |
| Online shopping 1.6 %, grocery in store 1.3 %, home / health 0.15 % | category one-hot |
| Age, distance to the merchant and city size: **no difference** | left out |
| Frauds come in **bursts**: ~10 frauds over ~1.9 days, then the card is blocked | per-card real-time state, and catch the first ones |
| The monthly fraud rate moves from 0.19 % to 1.04 % | time-based split, never random |

<p align="center">
  <img src="docs/images/behaviour.svg" alt="Every purchase compared with the card's own past" width="100%">
</p>

**29 features**, all strictly from **earlier** transactions:

- **amount vs the card's usual:** ratio to the median, and z-score
- **speed:** hours since the previous purchase, purchases in the last 1 h and 24 h
- **money spent recently:** in the last 1 h and 24 h, and vs the card's usual day
- **novelty:** first purchase in a category or at a merchant, and age of the card's history
- **context:** hour, night, customer age, category

A test rewrites every transaction after a moment in time and checks that no earlier feature changes.

---

## From a score to a decision

<p align="center">
  <img src="docs/images/decision.svg" alt="From a score to a decision in dollars" width="100%">
</p>

1. **Rank.** Logistic regression (the baseline) and LightGBM, each with and without class weights, are trained on Jan 2019 – Jun 2020.
2. **Calibrate.** An isotonic calibrator fitted on **Jul – Sep 2020** turns scores into real frequencies. The balanced models' raw scores are badly over-confident, and calibration fixes them without changing the ranking.
3. **Decide.** **Verify if `p(fraud) × amount > $5`.** A $1,311 purchase at 1 % risk is worth a check; a $20 one at 20 % is not.
4. **Gate on money.** Models are compared on **savings** over **Oct – Dec 2020**: the fraud money stopped, minus $5 for every alert.

**Explanations.** SHAP values (TreeSHAP, built into LightGBM) add up exactly to each score, and a test checks it. Each run logs the global importance and example reasons to MLflow. The API returns the top 3 reasons for every hold.

---

## Serving and monitoring

<p align="center">
  <img src="docs/images/production.svg" alt="Real-time scoring and the monitoring loop" width="100%">
</p>

### Serve

```mermaid
sequenceDiagram
    autonumber
    participant B as Bank
    participant A as FastAPI
    participant S as Card state
    participant M as @champion

    B->>A: POST /transactions {card, time, $940, shopping_net, merchant}
    A->>S: 29 features from the card's state (before this purchase)
    S-->>A: 20.9x usual · 12 min since last · new category …
    A->>M: probability → expected loss → decision
    M-->>A: p 0.81 · $761 at risk → verify + SHAP reasons
    A->>S: add the purchase to the card's state
    A-->>B: verify: "amount 20.9x this card's usual" …
```

| Endpoint | Purpose |
|---|---|
| `POST /transactions` | one payment → `approve` / `verify`, probability, expected loss, reasons |
| `GET /cards/{cc_num}` | what the API knows about a card: purchases, usual amount, last 24 h |
| `GET /health` · `GET /model` | liveness, champion version |
| `POST /reload` | force a champion refresh |
| `GET /metrics` | Prometheus metrics |

Duplicates and out-of-order purchases are refused with `409`, because they would corrupt a card's state. Unknown categories and negative amounts are refused with `422`.

**Replaying the test months** through the running API, for the cards hit by fraud: **412 of 435 frauds caught**, **99.8 %** of the fraud money stopped, 13 good customers held, **13 ms** p50 per transaction.

### Monitor

Chargebacks confirm a fraud **weeks** after the purchase, so `fraud-monitoring` checks a month twice:

1. **Day 1, no labels:** drift on the behaviour features, and the alert rate compared with what was measured before deployment.
2. **+30 days, labels in:** real recall and dollars saved, compared with the champion's own validation result.
3. **Retrain** on a sliding window (train ≤ M-2 · calibrate on M-1 · test on M). The gate re-scores the champion on the same month.

| | Real December 2020 | Simulated: fraudsters switch to small purchases |
|---|---|---|
| Day 1: drift | **23 %** (holiday shopping) | 19 %: missed |
| Day 1: alert rate | x0.62: normal | **x0.25**: the warning |
| +30 days: fraud money saved | **97.3 %** (before: 98.1 %) | **−9.9 %** (0 frauds caught) |
| Outcome | still good; retrained on drift, +$939 | retrained, **−$930 → +$6,308** |

**Drift isn't the same as a worse model.** The real December drifted a lot and the model was fine. The new pattern barely drifted and the model was broken. Only the labels tell, and the alert rate is the cheapest early hint.

---

## Getting started

### Prerequisites

- [uv](https://docs.astral.sh/uv/), Git, and the [MLOps platform](https://github.com/JNFernandes/mlops-platform) cloned next to this repo:

```
ml-engineering/
├── platform/mlops-platform/
└── projects/fraud-detection/   ← this repo
```

- Optional: [Docker Desktop](https://www.docker.com/products/docker-desktop/).

### Train, serve, replay, monitor

```powershell
uv sync
uv run dvc pull                                                  # raw data
uv run prefect server start                                      # second terminal
uv run python -m fraud_detection.pipeline                        # 4 candidates + gate (on savings)
uv run uvicorn fraud_detection.api:app --port 8000               # http://127.0.0.1:8000/docs
uv run python -m fraud_detection.replay --n 2000 --frauds-only   # third terminal
uv run python -m fraud_detection.monitoring --month 2020-12
uv run python -m fraud_detection.monitoring --month 2020-12 --simulate new_pattern
```

| | URL |
|---|---|
| 🧪 MLflow (`uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`) | http://127.0.0.1:5000 |
| 🔄 Prefect | http://127.0.0.1:4200 |
| ⚡ API docs | http://127.0.0.1:8000/docs |
| 📊 Drift reports | `data/monitoring/fraud_detection/drift_*.html` |

### Docker

The local registry stores Windows paths, so the champion is first exported to a plain folder:

```powershell
uv run python -m fraud_detection.export     # → models/champion
docker compose up --build                   # → http://127.0.0.1:8000/docs
```

---

## Tests & CI

```powershell
uv run pytest
```

| Suite | Covers |
|---|---|
| `test_dataset.py` | validation fails fast, personal data dropped, time split |
| `test_features.py` | every feature on hand-made cases, and **no feature sees the future** |
| `test_models.py` · `test_decision.py` | calibration turns scores into frequencies, cost in dollars, every candidate trains and saves |
| `test_explain.py` | **SHAP values add up to the score** (LightGBM and logistic), readable reasons |
| `test_online.py` | **live features equal training features**, transaction by transaction (incl. same-second purchases) |
| `test_api.py` · `test_export.py` | decisions, reasons, refusals, state updates, logging, the exported model |
| `test_monitoring.py` | sliding window, the new fraud pattern caught by the labels, months without fraud |

```mermaid
flowchart LR
    A([git push]) --> B[clone platform]
    B --> C[uv sync --frozen]
    C --> D[ruff check]
    D --> E[ruff format --check]
    E --> F[pytest]
    F --> G[docker build]
    G --> H([✅ green commit])

    style A fill:#534AB7,color:#fff,stroke:none
    style H fill:#1D9E75,color:#fff,stroke:none
    style F fill:#D85A30,color:#fff,stroke:none
    style G fill:#2F6FD6,color:#fff,stroke:none
```

---

## Project structure

```
fraud-detection/
├── src/fraud_detection/
│   ├── config.py              time split, alert cost, sliding retraining window
│   ├── dataset.py             SparkovDataset: ingest · validate · features · split
│   ├── features.py            29 per-card behaviour features (batch)
│   ├── online.py              per-card state: the same features in real time
│   ├── decision.py            calibration, the money rule, cost in dollars
│   ├── explain.py             SHAP contributions → reasons in words
│   ├── models/
│   │   ├── common.py          train → calibrate → decide → report; the saved model
│   │   ├── lightgbm_model.py
│   │   └── logistic_model.py
│   ├── pipeline.py            training flow: candidates → gate on savings
│   ├── api.py                 real-time scoring API
│   ├── replay.py              sends the test months through the API
│   ├── monitoring.py          day-1 checks, delayed labels, retraining, simulation
│   └── export.py              champion → folder, for Docker
├── tests/                     pytest suite, hand-made data with known answers
├── notebooks/01_explore.ipynb exploration and findings
├── docs/images/               diagrams used in this README
├── Dockerfile · docker-compose.yml
├── .github/workflows/ci.yml   lint · format · tests · image build
└── pyproject.toml / uv.lock
```

---

## Design decisions

| Decision | Why |
|---|---|
| **Features relative to the card's own past** | Fraud is about behaviour changing, not about who the customer is. Almost every card is hit once, so "bad cards" can't be learned. |
| **No fraud labels in the features** | "Frauds on this card recently" would be perfect and impossible: labels arrive weeks later. |
| **Calibrate on separate months** | Class weights make scores over-confident; `p × amount` only means dollars if `p` is a real probability. |
| **Decide with `p × amount > alert cost`** | One threshold for all amounts either misses big frauds or bothers customers over small ones. |
| **Gate on savings** | PR-AUC ranks transactions; the business cares about money stopped minus checks paid. |
| **Online state instead of recomputing history** | Real-time scoring can't scan a card's history on every payment; a test guarantees the same numbers. |
| **Watch the alert rate on day 1** | Labels are late; a sudden change in alerts is the cheapest sign that something moved. |
| **Re-score the champion on the same month** | After new data, old and new models must be compared on the same transactions. |

---

## Roadmap

| Phase | Project | Status |
|---|---|---|
| 0 | [MLOps platform](https://github.com/JNFernandes/mlops-platform) | ✅ |
| 1 | [Predictive maintenance](https://github.com/JNFernandes/predictive-maintenance) | ✅ |
| **2** | **Fraud detection** *(this repo)* | ✅ |
| 3 | Multimodal visual search: CLIP, vector DB, ONNX/TensorRT + Triton | next |
| 4 | Synthetic data factory: diffusion LoRA, MVTec AD | |
| 5 | 3D generative *(optional)*: Gaussian splatting | |

---

## License

MIT