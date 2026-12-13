"""Replay the test months through the running API, one transaction at a time.

Run (with the API running):
  uv run python -m fraud_detection.replay --n 2000
  uv run python -m fraud_detection.replay --n 2000 --frauds-only

Sends real transactions in time order, as if they were happening now, then compares
the API's decisions with what really happened (is_fraud): frauds caught, money stopped,
alerts on good customers, latency.
"""

import argparse
import time

import httpx
import numpy as np
import pandas as pd

from fraud_detection.dataset import SparkovDataset
from fraud_detection.online import WINDOWS


def live_transactions(live_from: pd.Timestamp, n: int, frauds_only: bool) -> pd.DataFrame:
    dataset = SparkovDataset()
    dataset.ingest()
    tx = dataset.transactions
    live = tx[tx.time >= live_from].sort_values(["time", "trans_num"])
    if frauds_only:  # the cards hit by fraud, from a little before their first fraud
        start = live[live.is_fraud == 1].groupby("cc_num").time.min() - WINDOWS["24h"]
        live = live[live.time >= live.cc_num.map(start)]
    return live.head(n)


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay test transactions through the API")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--frauds-only", action="store_true", help="only cards hit by fraud")
    args = parser.parse_args()

    with httpx.Client(base_url=args.url, timeout=30) as client:
        live_from = pd.Timestamp(client.get("/health").json()["live_from"])
        rows = live_transactions(live_from, args.n, args.frauds_only)
        print(f"Replaying {len(rows):,} transactions from {rows.time.min()} ...")
        results, latency = [], []
        for tx in rows.itertuples():
            body = {
                "trans_num": tx.trans_num,
                "cc_num": int(tx.cc_num),
                "time": tx.time.isoformat(),
                "amt": float(tx.amt),
                "category": tx.category,
                "merchant": tx.merchant,
            }
            start = time.perf_counter()
            r = client.post("/transactions", json=body)
            latency.append(1000 * (time.perf_counter() - start))
            if r.status_code != 200:
                print(f"  {tx.trans_num}: HTTP {r.status_code} {r.text[:120]}")
                continue
            results.append({**r.json(), "amt": tx.amt, "is_fraud": tx.is_fraud})

    if not results:
        print("\nNo transaction was scored: see the HTTP errors above.")
        print("409 = already sent (restart the API to replay again) · 503 = no model loaded")
        return
    res = pd.DataFrame(results)
    held = res.decision == "verify"
    fraud = res.is_fraud == 1
    print(f"\n{len(res):,} scored   {held.sum()} held for verification   {fraud.sum()} real frauds")
    print(f"frauds caught      {(held & fraud).sum()} / {fraud.sum()}")
    print(f"fraud $ stopped    ${res.amt[held & fraud].sum():,.0f} of ${res.amt[fraud].sum():,.0f}")
    print(f"good customers held {(held & ~fraud).sum()}")
    print(f"latency            p50 {np.percentile(latency, 50):.1f} ms   "
          f"p95 {np.percentile(latency, 95):.1f} ms")  # fmt: skip
    print("\nFirst holds:")
    for r in res[held].head(5).itertuples():
        truth = "FRAUD" if r.is_fraud else "legit"
        print(f"  ${r.amt:>8.2f}  p={r.fraud_probability:.2f}  [{truth}]  " + " · ".join(r.reasons))


if __name__ == "__main__":
    main()
