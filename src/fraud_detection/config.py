"""Project settings: where the data lives and how time is split."""

from dataclasses import dataclass, field, replace
from pathlib import Path

import pandas as pd
from mlops_platform.config import settings


@dataclass
class FraudConfig:
    # Where the data lives (inside THIS project, found via its pyproject.toml)
    raw_dir: Path = field(default_factory=lambda: settings.data_dir / "raw" / "sparkov")
    processed_dir: Path = field(default_factory=lambda: settings.data_dir / "processed" / "sparkov")

    # Time split: train < train_end <= validation < validation_end <= test < test_end
    # (Step 2: the fraud rate changes month to month, so never split at random)
    train_end: pd.Timestamp = field(default_factory=lambda: pd.Timestamp("2020-07-01"))
    validation_end: pd.Timestamp = field(default_factory=lambda: pd.Timestamp("2020-10-01"))
    test_end: pd.Timestamp | None = None  # None = until the data ends

    # The business assumption behind every decision (Step 6): what one alert costs.
    # An alert holds the payment and asks the customer to confirm (SMS, call, review);
    # $5 covers the operations cost and the annoyance of a good customer being stopped.
    # A missed fraud costs its full amount.
    alert_cost: float = 5.0

    def window_ending(self, month_end: pd.Timestamp) -> "FraudConfig":
        """Sliding window for retraining (Step 9), ending at `month_end`:
        test = the last month, validation = the month before (calibration), train = before.
        Processed files go to their own folder, so the default splits are not overwritten.
        """
        test_start = month_end - pd.DateOffset(months=1)
        return replace(
            self,
            processed_dir=self.processed_dir.with_name(
                f"{self.processed_dir.name}_until_{month_end:%Y-%m}"
            ),
            train_end=test_start - pd.DateOffset(months=1),
            validation_end=test_start,
            test_end=month_end,
        )
