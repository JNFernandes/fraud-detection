"""Real-time features must equal the training features, transaction by transaction."""

import numpy as np
import pandas as pd
import pytest
from conftest import make_dataset
from test_models import with_frauds_in_every_split

from fraud_detection.features import FEATURES, build_features
from fraud_detection.online import OnlineFeatureStore, RejectedTransaction


def realistic(df: pd.DataFrame) -> pd.DataFrame:
    """Noisy amounts, several categories and merchants, and some same-second purchases."""
    df = with_frauds_in_every_split(df)
    rng = np.random.default_rng(1)
    df["amt"] = np.round(df.amt * rng.uniform(0.2, 3.0, len(df)), 2)
    normal = df.is_fraud == 0
    df.loc[normal, "category"] = rng.choice(["grocery_pos", "home", "travel"], normal.sum())
    df.loc[normal, "merchant"] = rng.choice(["fraud_A", "fraud_B", "fraud_C"], normal.sum())
    twins = df.sample(10, random_state=1).assign(  # same card, same second, another purchase
        trans_num=lambda d: d.trans_num + "_twin", amt=lambda d: d.amt + 7
    )
    return pd.concat([df, twins], ignore_index=True)


@pytest.fixture
def transactions(tmp_path) -> pd.DataFrame:
    ds = make_dataset(tmp_path, realistic)
    ds.ingest()
    return ds.transactions


def replay(store: OnlineFeatureStore, rows: pd.DataFrame) -> pd.DataFrame:
    """Score each transaction from the state, THEN add it to the state (like the API)."""
    out = []
    for tx in rows.to_dict("records"):
        out.append(store.features(tx))
        store.update(tx)
    return pd.DataFrame(out)


def test_online_equals_training_from_scratch(transactions):
    store = OnlineFeatureStore()
    for card, dob in transactions.groupby("cc_num").dob.first().items():
        store.add_card(card, dob)
    online = replay(store, transactions)
    batch = build_features(transactions)[FEATURES]
    pd.testing.assert_frame_equal(online, batch, check_dtype=False, rtol=1e-9)


def test_online_equals_training_after_starting_from_history(transactions):
    """The API starts from the history until a date, then scores live transactions."""
    cut = pd.Timestamp("2020-08-10 23:20")  # in the middle of card 111's fraud burst
    store = OnlineFeatureStore.from_history(transactions, until=cut)
    live = transactions[transactions.time >= cut].sort_values(["time", "trans_num"])
    online = replay(store, live).set_index(live.index).sort_index()
    batch = build_features(transactions)[FEATURES]
    pd.testing.assert_frame_equal(online, batch.loc[online.index], check_dtype=False, rtol=1e-9)


def test_model_input_has_the_training_types(transactions):
    store = OnlineFeatureStore.from_history(transactions)
    tx = {"trans_num": "x", "cc_num": 111, "time": pd.Timestamp("2020-12-01"),
          "amt": 50.0, "category": "home", "merchant": "fraud_A"}  # fmt: skip
    frame = store.frame(tx)
    batch = build_features(transactions)
    for col in FEATURES:
        assert frame[col].dtype == batch[col].dtype, col
    assert frame.amt[0] == 50.0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"trans_num": "dup"}, "already scored"),
        ({"category": "crypto"}, "unknown category"),
        ({"time": pd.Timestamp("2020-01-01")}, "out of order"),
    ],
)
def test_transactions_that_would_corrupt_the_state_are_refused(transactions, change, message):
    store = OnlineFeatureStore.from_history(transactions)
    first = {"trans_num": "dup", "cc_num": 111, "time": pd.Timestamp("2020-12-01"),
             "amt": 10.0, "category": "home", "merchant": "fraud_A"}  # fmt: skip
    store.update(first)
    with pytest.raises(RejectedTransaction, match=message):
        store.check({**first, "trans_num": "new", **change})


def test_a_new_card_starts_with_no_history():
    store = OnlineFeatureStore()
    tx = {"trans_num": "a", "cc_num": 9, "time": pd.Timestamp("2020-12-01 10:00"),
          "amt": 25.0, "category": "home", "merchant": "fraud_A"}  # fmt: skip
    f = store.features(tx)
    assert np.isnan(f["amt_vs_median"]) and np.isnan(f["customer_age"])
    assert f["new_category"] == 1 and f["tx_count_24h"] == 0
