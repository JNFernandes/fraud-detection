"""Features: correct values on hand-made cases, and no feature can see the future."""

import numpy as np
import pandas as pd
import pytest
from conftest import FRAUD_TIME, make_dataset

from fraud_detection.features import CATEGORIES, FEATURES, build_features


def transactions(*rows) -> pd.DataFrame:
    """rows: (card, "YYYY-MM-DD HH:MM", amount, category, merchant)."""
    df = pd.DataFrame(rows, columns=["cc_num", "time", "amt", "category", "merchant"])
    df["time"] = pd.to_datetime(df.time)
    df["trans_num"] = [f"t{i}" for i in range(len(df))]
    df["dob"] = pd.Timestamp("1980-01-01")
    df["is_fraud"] = 0
    return df


ONE_CARD = transactions(
    (1, "2020-01-01 10:00", 10.0, "grocery_pos", "A"),
    (1, "2020-01-02 10:00", 20.0, "grocery_pos", "A"),
    (1, "2020-01-03 10:00", 30.0, "grocery_pos", "B"),
    (1, "2020-01-03 10:30", 600.0, "shopping_net", "C"),
    (1, "2020-01-03 23:45", 5.0, "shopping_net", "C"),
)


@pytest.fixture
def feats() -> pd.DataFrame:
    return build_features(ONE_CARD)


def test_output_has_every_feature_and_the_label(feats):
    assert set(FEATURES) <= set(feats.columns)
    assert "is_fraud" in feats
    assert len(feats) == len(ONE_CARD)


def test_amount_is_compared_with_the_cards_earlier_amounts(feats):
    # medians of EARLIER amounts: -, 10, 15, 20 → 30/15 = 2, 600/20 = 30
    assert np.isnan(feats.amt_vs_median[0])
    assert feats.amt_vs_median.tolist()[1:4] == [2.0, 2.0, 30.0]


def test_speed_counts_only_earlier_transactions(feats):
    assert feats.hours_since_prev.tolist()[1:] == [24.0, 24.0, 0.5, 13.25]
    # the 10:30 purchase: one purchase (10:00) in the hour before, none counting itself
    assert feats.tx_count_1h[3] == 1 and feats.spent_1h[3] == 30.0
    assert feats.tx_count_24h[3] == 1 and feats.spent_24h[3] == 30.0
    assert feats.tx_count_1h[0] == 0 and feats.spent_24h[0] == 0


def test_novelty_flags(feats):
    assert feats.new_category.tolist() == [1, 0, 0, 1, 0]
    assert feats.new_merchant.tolist() == [1, 0, 1, 1, 0]
    assert feats.card_age_days.tolist()[:3] == [0.0, 1.0, 2.0]


def test_context(feats):
    assert feats.hour.tolist() == [10, 10, 10, 10, 23]
    assert feats.is_night.tolist() == [0, 0, 0, 0, 1]
    assert feats.customer_age[0] == pytest.approx(40.0, abs=0.01)
    cats = feats[[f"cat_{c}" for c in CATEGORIES]]
    assert cats.shape[1] == 14  # always all 14, even if some never appear
    assert (cats.sum(axis=1) == 1).all()
    assert cats.cat_shopping_net.tolist() == [0, 0, 0, 1, 1]


def test_cards_never_mix():
    two = transactions(
        (1, "2020-01-01 10:00", 10.0, "home", "A"),
        (2, "2020-01-01 10:10", 500.0, "home", "A"),
        (2, "2020-01-01 10:20", 50.0, "home", "A"),
    )
    f = build_features(two)
    assert f.tx_count_1h.tolist() == [0, 0, 1]  # card 1's purchase is not card 2's history
    assert f.new_merchant.tolist() == [1, 1, 0]
    assert f.amt_vs_median[2] == pytest.approx(0.1)


def test_unsorted_input_is_refused():
    with pytest.raises(ValueError, match="sorted"):
        build_features(ONE_CARD.iloc[::-1])


def test_features_never_use_the_future(tmp_path):
    """Change everything from a moment on: features BEFORE that moment must not move."""
    cut = FRAUD_TIME

    def rewrite_future(df):
        later = pd.to_datetime(df.trans_date_trans_time) >= cut
        df.loc[later, "amt"] *= 7
        df.loc[later, "category"] = "travel"
        df.loc[later, "merchant"] = "fraud_Elsewhere"
        df.loc[later, "is_fraud"] = 1
        return df

    def features_before_cut(ds):
        ds.ingest()
        f = build_features(ds.transactions)
        return f[f.time < cut].reset_index(drop=True)

    original = features_before_cut(make_dataset(tmp_path / "a"))
    changed = features_before_cut(make_dataset(tmp_path / "b", rewrite_future))
    pd.testing.assert_frame_equal(original[FEATURES], changed[FEATURES])


def test_the_fraud_burst_stands_out(dataset):
    dataset.ingest()
    f = build_features(dataset.transactions)
    burst = f[f.is_fraud == 1].reset_index(drop=True)
    assert (burst.amt_vs_median > 15).all()  # 900 vs a usual of ~42
    assert burst.tx_count_1h.tolist() == [0, 1, 2]  # minutes apart
    assert burst.new_category[0] == 1  # first time this card shops online
