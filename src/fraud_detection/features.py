"""Per-card behaviour features: every transaction compared with the card's own past.

Every feature uses only what a bank knows AT the moment of payment: the current
transaction (amount, category, merchant, time) and the card's EARLIER transactions.
Nothing from later transactions, and never the fraud labels (they arrive weeks later).
tests/test_features.py checks this.
"""

import numpy as np
import pandas as pd

CATEGORIES = [
    "entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos",
    "health_fitness", "home", "kids_pets", "misc_net", "misc_pos", "personal_care",
    "shopping_net", "shopping_pos", "travel",
]  # fmt: skip

KEYS = ["trans_num", "cc_num", "time"]  # identify a transaction, never features
CONTEXT = ["category", "merchant", "amt"]  # raw values kept next to the features
LABEL = "is_fraud"
WINDOWS = ("1h", "24h")

FEATURES = [
    # amount vs the card's usual (Step 2: the strongest signal)
    "log_amt",
    "amt_vs_median",
    "amt_zscore",
    # speed
    "hours_since_prev",
    "tx_count_1h",
    "tx_count_24h",
    # money spent recently (before this transaction)
    "spent_1h",
    "spent_24h",
    "spent_24h_vs_usual",
    # novelty
    "new_category",
    "new_merchant",
    "card_age_days",
    # context
    "hour",
    "is_night",
    "customer_age",
    *[f"cat_{c}" for c in CATEGORIES],
]


def _past(series: pd.core.groupby.SeriesGroupBy, how: str) -> pd.Series:
    """Statistic of the card's EARLIER transactions (expanding, shifted by one)."""
    return series.transform(lambda s: getattr(s.expanding(), how)().shift(1))


def build_features(tx: pd.DataFrame) -> pd.DataFrame:
    """tx: transactions sorted by card then time → keys + context + FEATURES + label."""
    df = tx.reset_index(drop=True)
    time_goes_back = df.groupby("cc_num", sort=False).time.diff().dt.total_seconds() < 0
    if not df.cc_num.is_monotonic_increasing or time_goes_back.any():
        raise ValueError("transactions must be sorted by cc_num, then time")
    g = df.groupby("cc_num", sort=False)
    out = df[KEYS + CONTEXT].copy()

    # Amount vs the card's usual
    out["log_amt"] = np.log1p(df.amt)
    out["amt_vs_median"] = df.amt / _past(g.amt, "median")
    std = _past(g.amt, "std").replace(0, np.nan)
    out["amt_zscore"] = (df.amt - _past(g.amt, "mean")) / std

    # Speed and money spent in the last 1 h / 24 h, BEFORE this transaction (closed="left")
    out["hours_since_prev"] = g.time.diff().dt.total_seconds() / 3600
    by_card = df.set_index("time").groupby("cc_num", sort=False).amt
    for w in WINDOWS:
        window = by_card.rolling(w, closed="left")
        out[f"tx_count_{w}"] = window.count().fillna(0).to_numpy()
        out[f"spent_{w}"] = window.sum().fillna(0).to_numpy()

    # Card history: age, usual daily spend
    out["card_age_days"] = (df.time - g.time.transform("first")).dt.total_seconds() / 86400
    spent_before = g.amt.cumsum() - df.amt
    usual_daily = spent_before / out.card_age_days.clip(lower=1)
    out["spent_24h_vs_usual"] = ((out.spent_24h + df.amt) / usual_daily).replace(np.inf, np.nan)

    # Novelty: first time this card buys in this category / at this merchant
    out["new_category"] = (df.groupby(["cc_num", "category"]).cumcount() == 0).astype("int8")
    out["new_merchant"] = (df.groupby(["cc_num", "merchant"]).cumcount() == 0).astype("int8")

    # Context
    out["hour"] = df.time.dt.hour.astype("int8")
    out["is_night"] = ((out.hour >= 22) | (out.hour < 4)).astype("int8")
    out["customer_age"] = (df.time - df.dob).dt.days / 365.25
    categories = pd.Categorical(df.category, categories=CATEGORIES)
    out[[f"cat_{c}" for c in CATEGORIES]] = pd.get_dummies(categories).to_numpy("int8")

    out[LABEL] = df[LABEL].to_numpy()
    return out
