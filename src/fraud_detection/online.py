"""Real-time feature store: each card's state, updated after every transaction.

In training, features.py computes everything at once with pandas over the full history.
In production there is no history table to recompute: a payment arrives, it must be
scored in milliseconds, and then the card's state moves on. This module keeps, per card,
just what the 29 features need:

    sorted past amounts (median) · running mean/variance · last purchase time
    purchases of the last 24 h · categories and merchants seen · first purchase time

It must give EXACTLY the training features (tests/test_online.py replays transactions
one by one and compares with features.py). Different numbers at serving time than at
training time is the classic silent production bug: training/serving skew.
"""

import bisect
import math
import threading
from collections import deque
from dataclasses import dataclass, field

import pandas as pd

from fraud_detection.features import CATEGORIES, FEATURES

# Stored as small integers in training (features.py); everything else is a float
INT_FEATURES = {"new_category", "new_merchant", "hour", "is_night"} | {
    f"cat_{c}" for c in CATEGORIES
}
WINDOWS = {"1h": pd.Timedelta(1, unit="h"), "24h": pd.Timedelta(24, unit="h")}


class RejectedTransaction(ValueError):
    """The transaction can't be scored correctly (duplicate, out of order, unknown value)."""


@dataclass
class CardState:
    dob: pd.Timestamp | None = None
    first_time: pd.Timestamp | None = None
    last_time: pd.Timestamp | None = None
    amounts: list[float] = field(default_factory=list)  # sorted: the median in O(1)
    mean: float = 0.0  # running mean and sum of squared deviations (Welford)
    m2: float = 0.0
    total: float = 0.0
    recent: deque = field(default_factory=deque)  # (time, amount) of the last 24 h
    categories: set[str] = field(default_factory=set)
    merchants: set[str] = field(default_factory=set)

    @property
    def n(self) -> int:
        return len(self.amounts)

    def median(self) -> float:
        a, n = self.amounts, self.n
        if n == 0:
            return math.nan
        return a[n // 2] if n % 2 else (a[n // 2 - 1] + a[n // 2]) / 2

    def std(self) -> float:
        return math.sqrt(self.m2 / (self.n - 1)) if self.n >= 2 else math.nan


class OnlineFeatureStore:
    def __init__(self):
        self.cards: dict[int, CardState] = {}
        self.seen: set[str] = set()  # transactions already scored (no double counting)
        self.lock = threading.Lock()

    # ------------------------------------------------------------- start-up
    @classmethod
    def from_history(cls, history: pd.DataFrame, until: pd.Timestamp | None = None):
        """Build every card's state from past transactions (sorted by card, then time)."""
        store = cls()
        if until is not None:
            history = history[history.time < until]
        for card, h in history.groupby("cc_num", sort=False):
            amounts = h.amt.to_numpy(float)
            last = h.time.iloc[-1]
            recent = h[h.time >= last - WINDOWS["24h"]]
            store.cards[int(card)] = CardState(
                dob=h.dob.iloc[0],
                first_time=h.time.iloc[0],
                last_time=last,
                amounts=sorted(amounts.tolist()),
                mean=float(amounts.mean()),
                m2=float(((amounts - amounts.mean()) ** 2).sum()),
                total=float(amounts.sum()),
                recent=deque(zip(recent.time, recent.amt.astype(float), strict=True)),
                categories=set(h.category),
                merchants=set(h.merchant),
            )
        return store

    def add_card(self, card: int, dob: pd.Timestamp | None) -> None:
        """A card the store has never seen (a new customer)."""
        self.cards.setdefault(card, CardState(dob=dob))

    # -------------------------------------------------------------- scoring
    def check(self, tx: dict) -> None:
        if tx["trans_num"] in self.seen:
            raise RejectedTransaction(f"transaction {tx['trans_num']} was already scored")
        if tx["category"] not in CATEGORIES:
            raise RejectedTransaction(f"unknown category '{tx['category']}'")
        state = self.cards.get(tx["cc_num"])
        if state and state.last_time is not None and tx["time"] < state.last_time:
            raise RejectedTransaction(
                f"out of order: card's last purchase was at {state.last_time}"
            )

    def features(self, tx: dict) -> dict:
        """The 29 features of `tx`, from the card's state BEFORE it (same as features.py)."""
        s = self.cards.get(tx["cc_num"]) or CardState()
        t, amt = tx["time"], float(tx["amt"])
        f = {"log_amt": math.log1p(amt)}

        median, std = s.median(), s.std()
        f["amt_vs_median"] = amt / median if s.n else math.nan
        f["amt_zscore"] = (amt - s.mean) / std if std and not math.isnan(std) else math.nan

        f["hours_since_prev"] = (
            (t - s.last_time).total_seconds() / 3600 if s.last_time is not None else math.nan
        )
        for name, width in WINDOWS.items():  # [t - width, t): before this purchase
            inside = [a for when, a in s.recent if t - width <= when < t]
            f[f"tx_count_{name}"] = float(len(inside))
            f[f"spent_{name}"] = float(sum(inside))

        age = (t - s.first_time).total_seconds() / 86400 if s.first_time is not None else 0.0
        f["card_age_days"] = age
        usual_daily = s.total / max(age, 1.0)
        f["spent_24h_vs_usual"] = (
            (f["spent_24h"] + amt) / usual_daily if usual_daily > 0 else math.nan
        )

        f["new_category"] = int(tx["category"] not in s.categories)
        f["new_merchant"] = int(tx["merchant"] not in s.merchants)
        f["hour"] = t.hour
        f["is_night"] = int(t.hour >= 22 or t.hour < 4)
        f["customer_age"] = (t - s.dob).days / 365.25 if s.dob is not None else math.nan
        for c in CATEGORIES:
            f[f"cat_{c}"] = int(tx["category"] == c)
        return {name: f[name] for name in FEATURES}

    def update(self, tx: dict) -> None:
        """After scoring: this transaction becomes part of the card's history."""
        s = self.cards.setdefault(tx["cc_num"], CardState())
        t, amt = tx["time"], float(tx["amt"])
        if s.first_time is None:
            s.first_time = t
        s.last_time = t
        bisect.insort(s.amounts, amt)
        delta = amt - s.mean  # Welford: numerically stable running variance
        s.mean += delta / s.n
        s.m2 += delta * (amt - s.mean)
        s.total += amt
        s.recent.append((t, amt))
        while s.recent and s.recent[0][0] < t - WINDOWS["24h"]:
            s.recent.popleft()
        s.categories.add(tx["category"])
        s.merchants.add(tx["merchant"])
        self.seen.add(tx["trans_num"])

    def frame(self, tx: dict) -> pd.DataFrame:
        """features(tx) as the one-row DataFrame the model expects: same columns AND types
        as in training (MLflow checks them), plus the amount for the decision."""
        row = pd.DataFrame([{**self.features(tx), "amt": float(tx["amt"])}])
        return row.astype({c: ("int8" if c in INT_FEATURES else "float64") for c in row})
