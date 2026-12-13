"""SparkovDataset: loading, validation and the time split."""

import pandas as pd
import pytest
from conftest import FRAUD_TIME, make_dataset


def test_ingest_joins_both_files_and_drops_personal_data(dataset):
    dataset.ingest()
    df = dataset.transactions
    assert len(df) == 2 * 103 + 3  # 103 days x 2 cards + 3 frauds, from both files
    assert df.is_fraud.sum() == 3
    assert not {"first", "last", "gender", "street", "city", "job"} & set(df.columns)
    assert df.time.dtype.kind == "M"


def test_transactions_are_sorted_by_card_then_time(dataset):
    dataset.ingest()
    df = dataset.transactions
    assert df.equals(df.sort_values(["cc_num", "time", "trans_num"], ignore_index=True))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda df: df.assign(amt=df.amt.where(df.index != 5, -1.0)), "amount <= 0"),
        (lambda df: pd.concat([df, df.iloc[[0]]]), "duplicated trans_num"),
        (lambda df: df.assign(category=df.category.replace("grocery_pos", "crypto")), "unknown"),
        (lambda df: df.assign(merch_lat=df.merch_lat.where(df.index != 3, 95.0)), "coordinates"),
        (lambda df: df.assign(amt=df.amt.where(df.index != 7)), "missing values"),
    ],
)
def test_validation_rejects_bad_data(tmp_path, change, message):
    dataset = make_dataset(tmp_path, change)
    dataset.ingest()
    with pytest.raises(ValueError, match=message):
        dataset.validate()


def test_split_is_by_time_and_complete(dataset):
    splits = dataset.run()
    train, val, test = (pd.read_parquet(p) for p in (splits.train, splits.validation, splits.test))
    c = dataset.config
    assert train.time.max() < c.train_end <= val.time.min()
    assert val.time.max() < c.validation_end <= test.time.min()
    assert len(train) + len(val) + len(test) == len(dataset.transactions)
    assert FRAUD_TIME in set(val.time)  # the fraud burst (August) is in validation


def test_fingerprint_changes_with_the_data(tmp_path):
    a = make_dataset(tmp_path / "a").fingerprint()
    b = make_dataset(tmp_path / "b", lambda df: df.assign(amt=df.amt + 1)).fingerprint()
    assert a != b
    assert a == make_dataset(tmp_path / "c").fingerprint()
