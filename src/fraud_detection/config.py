"""Project settings: where the data lives and how time is split."""

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from mlops_platform.config import settings


@dataclass
class FraudConfig:
    # Where the data lives (inside THIS project, found via its pyproject.toml)
    raw_dir: Path = field(default_factory=lambda: settings.data_dir / "raw" / "sparkov")
    processed_dir: Path = field(default_factory=lambda: settings.data_dir / "processed" / "sparkov")

    # Time split: train < train_end <= validation < validation_end <= test
    # (Step 2: the fraud rate changes month to month, so never split at random)
    train_end: pd.Timestamp = field(default_factory=lambda: pd.Timestamp("2020-07-01"))
    validation_end: pd.Timestamp = field(default_factory=lambda: pd.Timestamp("2020-10-01"))

    # The business assumption behind every decision (Step 6): what one alert costs.
    # An alert holds the payment and asks the customer to confirm (SMS, call, review);
    # $5 covers the operations cost and the annoyance of a good customer being stopped.
    # A missed fraud costs its full amount.
    alert_cost: float = 5.0
