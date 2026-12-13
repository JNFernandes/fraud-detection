"""Monitoring: sliding window, the simulated new fraud pattern, the month check."""

import numpy as np
import pandas as pd
import pytest
from conftest import make_dataset

from fraud_detection.config import FraudConfig
from fraud_detection.features import CATEGORIES, build_features
from fraud_detection.monitoring import NewPatternDataset, check_month, small_purchase_fraud

MONTH = pd.Timestamp("2020-12-01")
END = pd.Timestamp("2021-01-01")
BASELINE = {"val_alerts_per_1000_tx": 5.0, "val_savings_share": 0.95}


def fleet(new_pattern: bool) -> pd.DataFrame:
    """40 cards over 2020, normal life + one fraud burst of big online purchases each."""
    rng = np.random.default_rng(0)
    rows = []
    for card in range(40):
        t, burst = (
            pd.Timestamp("2020-01-01"),
            pd.Timestamp("2020-02-01") + pd.Timedelta(int(rng.integers(0, 330)), unit="D"),
        )
        while t < END:
            if burst <= t < burst + pd.Timedelta(1, unit="D"):
                for k in range(5):
                    when = t + pd.Timedelta(15 * k, unit="min")
                    rows.append((card, when, float(rng.uniform(400, 1000)), "shopping_net", 1))
                t = burst + pd.Timedelta(2, unit="D")
            amount = round(float(rng.lognormal(3.5, 0.6)), 2)
            rows.append((card, t, amount, str(rng.choice(CATEGORIES[:6])), 0))
            t += pd.Timedelta(float(rng.exponential(10)), unit="h")
    tx = pd.DataFrame(rows, columns=["cc_num", "time", "amt", "category", "is_fraud"])
    tx["merchant"] = "fraud_M" + (tx.index % 30).astype(str)
    tx["trans_num"] = [f"t{i}" for i in range(len(tx))]
    tx["dob"] = pd.Timestamp("1980-01-01")
    tx = tx.sort_values(["cc_num", "time"], ignore_index=True)
    if new_pattern:
        small_purchase_fraud(tx, pd.Timestamp("2020-08-01"))
    return build_features(tx)


class BigAmountModel:
    """A champion that learned 'fraud = a big amount for this card'."""

    def predict(self, df):
        p = np.where((df.amt > 200) & (df.amt_vs_median > 5), 0.9, 0.001)
        return pd.DataFrame({"fraud_probability": p, "alert": (p * df.amt > 5).astype(int)})


def check(tmp_path, new_pattern: bool):
    return check_month(
        fleet(new_pattern),
        BigAmountModel(),
        pd.Timestamp("2020-09-01"),
        END,
        pd.Timestamp("2020-07-01"),
        BASELINE,
        alert_cost=5.0,
        report_path=tmp_path / "drift.html",
    )


def test_window_ending_tests_on_the_last_month(tmp_path):
    c = FraudConfig().window_ending(END)
    assert (c.train_end, c.validation_end, c.test_end) == (
        pd.Timestamp("2020-11-01"),
        MONTH,
        END,
    )
    assert c.processed_dir.name.endswith("_until_2021-01")


def test_window_split_drops_what_comes_after(tmp_path):
    ds = make_dataset(tmp_path)
    ds.config.train_end, ds.config.validation_end = (
        pd.Timestamp("2020-08-01"),
        pd.Timestamp("2020-09-01"),
    )
    ds.config.test_end = pd.Timestamp("2020-10-01")
    test = pd.read_parquet(ds.run().test)
    assert test.time.min() >= pd.Timestamp("2020-09-01")
    assert test.time.max() < pd.Timestamp("2020-10-01")  # October is not in the window


def test_new_pattern_shrinks_only_later_frauds():
    tx = pd.DataFrame(
        {
            "time": pd.to_datetime(["2020-07-01", "2020-09-01", "2020-09-01"]),
            "amt": [900.0, 900.0, 900.0],
            "is_fraud": [1, 1, 0],
        }
    )
    small_purchase_fraud(tx, pd.Timestamp("2020-08-01"))
    assert tx.amt.tolist() == [900.0, 60.0, 900.0]


def test_new_pattern_dataset_keeps_its_own_files(tmp_path):
    ds = NewPatternDataset(make_dataset(tmp_path).config)
    assert ds.config.processed_dir.name.endswith("_new_pattern")
    assert "new_pattern" in ds.fingerprint()


def test_a_normal_month_needs_no_action(tmp_path):
    report = check(tmp_path, new_pattern=False)
    assert report.savings_share > 0.9
    assert not report.savings_dropped
    assert report.drift.report_path.exists()


def test_the_new_pattern_is_caught_by_the_labels(tmp_path):
    report = check(tmp_path, new_pattern=True)
    assert report.frauds > 0
    assert report.recall < 0.2  # small frauds slip under the "big amount" rule
    assert report.savings_dropped and report.needs_retraining
    assert report.alert_rate_ratio < 0.5  # day 1 hint: far fewer alerts than usual
    assert "savings" in report.summary() or "saved" in report.summary()


@pytest.mark.parametrize("new_pattern", [False, True])
def test_report_reads_like_a_monthly_review(tmp_path, new_pattern):
    text = check(tmp_path, new_pattern).summary()
    assert "DAY 1 (no labels)" in text and "+30 DAYS (labels)" in text


def test_a_month_without_fraud_is_not_a_drop_in_savings(tmp_path):
    report = check(tmp_path, new_pattern=False)
    quiet = type(report)(**{**report.__dict__, "frauds": 0, "savings_share": 0.0})
    assert not quiet.savings_dropped
    assert "can't be judged" in quiet.summary()
