"""SparkovDataset: this project's BaseDataset.

ingest   -> load both raw CSVs as one timeline, keep only what the model may use
validate -> check columns, values and identifiers
split    -> per-card features, then a time-based split into train / validation / test

Run:  uv run python -m fraud_detection.dataset
"""

import hashlib
import logging

import pandas as pd
from mlops_platform.core.interfaces import BaseDataset, DataSplits

from fraud_detection.config import FraudConfig
from fraud_detection.features import CATEGORIES, FEATURES, build_features

log = logging.getLogger(__name__)

FILES = ("fraudTrain.csv", "fraudTest.csv")  # two consecutive periods, joined in ingest

# Kept from the raw files. Left out on purpose (Step 2): name, gender, street, city, state,
# zip, job → personal data with no fraud signal. dob is kept only to derive the age.
COLUMNS = {
    "trans_num": "string",  # transaction ID
    "cc_num": "int64",  # card: the key for the card's history, never a feature
    "trans_date_trans_time": "string",
    "merchant": "string",
    "category": "string",
    "amt": "float64",
    "lat": "float64",  # cardholder's home
    "long": "float64",
    "city_pop": "int64",
    "dob": "string",
    "merch_lat": "float64",
    "merch_long": "float64",
    "is_fraud": "int8",
}


class SparkovDataset(BaseDataset):
    name = "sparkov"

    def __init__(self, config: FraudConfig | None = None):
        self.config = config or FraudConfig()
        self.transactions = pd.DataFrame()

    # ------------------------------------------------------------------ ingest
    def ingest(self) -> None:
        """Load both CSVs as one timeline, sorted by card then time."""
        paths = [self.config.raw_dir / f for f in FILES]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "Raw data not found (run `uv run dvc pull`):\n- " + "\n- ".join(missing)
            )
        df = pd.concat(
            [pd.read_csv(p, usecols=list(COLUMNS), dtype=COLUMNS) for p in paths],
            ignore_index=True,
        )
        df["time"] = pd.to_datetime(df.pop("trans_date_trans_time"))
        df["dob"] = pd.to_datetime(df.dob)
        self.transactions = df.sort_values(["cc_num", "time", "trans_num"], ignore_index=True)
        log.info(
            "Loaded %s transactions, %s cards, %s → %s",
            f"{len(df):,}",
            f"{df.cc_num.nunique():,}",
            df.time.min(),
            df.time.max(),
        )

    # ---------------------------------------------------------------- validate
    def validate(self) -> None:
        """Fail fast with a clear message: bad data must never reach training."""
        df = self.transactions
        problems = []
        if df.empty:
            problems.append("no transactions (call ingest() first)")
        nulls = df.columns[df.isna().any()].tolist()
        if nulls:
            problems.append(f"missing values in {nulls}")
        if not df.trans_num.is_unique:
            problems.append(f"{df.trans_num.duplicated().sum()} duplicated trans_num")
        if (df.amt <= 0).any():
            problems.append(f"{(df.amt <= 0).sum()} transactions with amount <= 0")
        if not df.is_fraud.isin([0, 1]).all():
            problems.append("is_fraud must be 0 or 1")
        unknown = set(df.category.unique()) - set(CATEGORIES)
        if unknown:
            problems.append(f"unknown categories {sorted(unknown)}")
        coords = df[["lat", "merch_lat"]].abs().gt(90).any(axis=None) or df[
            ["long", "merch_long"]
        ].abs().gt(180).any(axis=None)
        if coords:
            problems.append("coordinates out of range")
        if problems:
            raise ValueError("Invalid raw data:\n- " + "\n- ".join(problems))
        log.info("Validation passed")

    # ------------------------------------------------------------------- split
    def assign_split(self, df: pd.DataFrame) -> pd.Series:
        """train < train_end <= validation < validation_end <= test < test_end."""
        c = self.config
        split = pd.Series("test", index=df.index)
        split[df.time < c.validation_end] = "validation"
        split[df.time < c.train_end] = "train"
        if c.test_end is not None:  # a window: nothing after it
            split[df.time >= c.test_end] = "unused"
        return split

    def split(self) -> DataSplits:
        """Features first (each card's full history), then cut the timeline."""
        df = build_features(self.transactions)
        log.info("Built %d features for %s transactions", len(FEATURES), f"{len(df):,}")
        df["split"] = self.assign_split(df)
        out = self.config.processed_dir
        out.mkdir(parents=True, exist_ok=True)
        paths = {}
        for name in ("train", "validation", "test"):
            part = df[df.split == name].drop(columns="split")
            paths[name] = out / f"{name}.parquet"
            part.to_parquet(paths[name], index=False)
            log.info(
                "%-10s %9s rows  %s → %s  fraud %.3f%%",
                name,
                f"{len(part):,}",
                part.time.min().date(),
                part.time.max().date(),
                100 * part.is_fraud.mean(),
            )
        return DataSplits(train=paths["train"], validation=paths["validation"], test=paths["test"])

    # ------------------------------------------------------------- fingerprint
    def fingerprint(self) -> str:
        """md5 of the raw files: changes whenever the data changes (logged with every run)."""
        h = hashlib.md5()
        for f in FILES:
            with open(self.config.raw_dir / f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
        return h.hexdigest()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    SparkovDataset().run()
