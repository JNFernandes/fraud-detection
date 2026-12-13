"""Shared test data: a tiny hand-made dataset in the raw Sparkov format.

2 cards. Card 111: normal small purchases, then a fraud burst on 2020-08-10.
Card 222: normal only. Transactions span 2020-06-25 → 2020-10-05, so every split has rows.
"""

import pandas as pd
import pytest

from fraud_detection.config import FraudConfig
from fraud_detection.dataset import SparkovDataset

FRAUD_TIME = pd.Timestamp("2020-08-10 23:15")


def make_raw() -> pd.DataFrame:
    rows = []
    days = pd.date_range("2020-06-25 12:00", "2020-10-05 12:00", freq="D")
    for card, home in [(111, (40.0, -75.0)), (222, (35.0, -90.0))]:
        for i, day in enumerate(days):
            rows.append((card, day, "grocery_pos", 40.0 + i % 5, home, 0))
    for k in range(3):  # card 111's fraud burst: big online purchases, minutes apart
        rows.append((111, FRAUD_TIME + pd.Timedelta(10 * k, unit="min"), "shopping_net", 900.0,
                     (40.0, -75.0), 1))  # fmt: skip
    df = pd.DataFrame(rows, columns=["cc_num", "time", "category", "amt", "home", "is_fraud"])
    df["trans_date_trans_time"] = df.time.dt.strftime("%Y-%m-%d %H:%M:%S")
    df["lat"], df["long"] = zip(*df.home, strict=True)
    df["merch_lat"], df["merch_long"] = df.lat + 0.3, df.long - 0.3
    df["trans_num"] = [f"t{i:05d}" for i in range(len(df))]
    df["merchant"] = "fraud_Shop"
    df["city_pop"] = 1000
    df["dob"] = "1980-05-01"
    for col in ["first", "last", "gender", "street", "city", "state", "zip", "job", "unix_time"]:
        df[col] = "x"
    return df.drop(columns=["time", "home"])


def write_raw(raw_dir, modify=None) -> None:
    """Write the test data as the two raw CSVs (split in time, like the real files)."""
    df = make_raw()
    if modify is not None:
        df = modify(df)
    raw_dir.mkdir(parents=True, exist_ok=True)
    first = df.trans_date_trans_time < "2020-07-21"
    df[first].reset_index(drop=True).to_csv(raw_dir / "fraudTrain.csv")
    df[~first].reset_index(drop=True).to_csv(raw_dir / "fraudTest.csv")


def make_dataset(tmp_path, modify=None) -> SparkovDataset:
    write_raw(tmp_path / "raw", modify)
    return SparkovDataset(FraudConfig(raw_dir=tmp_path / "raw", processed_dir=tmp_path / "out"))


@pytest.fixture
def dataset(tmp_path) -> SparkovDataset:
    return make_dataset(tmp_path)
