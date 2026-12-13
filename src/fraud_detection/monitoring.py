"""Step 9: is the champion still saving money? Check one month, retrain if not.

Run (Prefect server running):
  uv run python -m fraud_detection.monitoring --month 2020-12
  uv run python -m fraud_detection.monitoring --month 2020-12 --simulate new_pattern

Fraud labels (chargebacks) arrive weeks after the purchase, so a month is checked twice:

1. Day 1, no labels: is the data drifting? Is the alert rate what we measured before
   deploying? (cheap early warnings: they can't say if the model is still right)
2. ~30 days later, labels in: real recall, money stopped, savings, compared with the
   champion's own validation result (the number we trusted when we deployed it)
3. Retrain if: drift, or the share of fraud money saved fell more than 10 points.
   Sliding window: train ≤ M-2 · calibrate on M-1 · test on M; the gate re-scores the
   champion on the same month, so old and new models are compared on the same data.

--simulate new_pattern: from 2020-08-01 fraudsters switch to many SMALL purchases
(amounts / 15). The model learned "fraud = big amounts"; the purchases look normal,
so drift checks barely move, and only the late labels show the money being lost.
"""

import argparse
import logging
from dataclasses import dataclass, replace

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from mlops_platform.config import settings
from mlops_platform.core.registry import CHAMPION, champion_version, load_champion
from mlops_platform.monitoring.drift import DriftResult, detect_drift
from mlops_platform.pipelines.training import run_training
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

from fraud_detection.config import FraudConfig
from fraud_detection.dataset import SparkovDataset
from fraud_detection.decision import cost_metrics
from fraud_detection.features import CATEGORIES, FEATURES, build_features
from fraud_detection.models import classification_metrics
from fraud_detection.pipeline import MODEL_NAME, candidates

log = logging.getLogger(__name__)

LABEL_DELAY_DAYS = 30  # chargebacks: a fraud is confirmed weeks after the purchase
DRIFT_SHARE = 0.2  # early warning if >= 20 % of the watched features drifted
ALERT_RATE_BAND = (0.5, 2.0)  # early warning if alerts per 1000 tx halve or double
MAX_SAVINGS_DROP = 0.10  # retrain if the share of fraud money saved fell > 10 points
REFERENCE_ROWS = 50_000  # sample of the champion's training period for the drift test
TRAIN_END_TAG = "train_end"  # on each model version: where its training data stopped

# Behaviour features watched for drift. Left out on purpose: card_age_days and
# customer_age grow every month by design, so they would "drift" every month.
WATCHED = [
    "log_amt", "amt_vs_median", "amt_zscore", "hours_since_prev", "tx_count_1h",
    "tx_count_24h", "spent_1h", "spent_24h", "spent_24h_vs_usual", "new_category",
    "new_merchant", "hour", *[f"cat_{c}" for c in CATEGORIES],
]  # fmt: skip


# ------------------------------------------------------------- the simulation
NEW_PATTERN_START = pd.Timestamp("2020-08-01")


def small_purchase_fraud(tx: pd.DataFrame, start: pd.Timestamp, divide_by: float = 15.0):
    """In place: from `start`, every fraud is a small purchase (amount / divide_by)."""
    new = (tx.time >= start) & (tx.is_fraud == 1)
    tx.loc[new, "amt"] = (tx.loc[new, "amt"] / divide_by).round(2).clip(lower=1.0)


class NewPatternDataset(SparkovDataset):
    """The same data, except that from 2020-08-01 fraudsters make small purchases."""

    def __init__(self, config: FraudConfig | None = None, start: pd.Timestamp = NEW_PATTERN_START):
        super().__init__(config)
        self.start = start
        out = self.config.processed_dir
        self.config = replace(self.config, processed_dir=out.with_name(f"{out.name}_new_pattern"))

    def ingest(self) -> None:
        super().ingest()
        small_purchase_fraud(self.transactions, self.start)
        log.warning("SIMULATION: frauds are small purchases from %s", self.start.date())

    def fingerprint(self) -> str:
        return f"{super().fingerprint()}+new_pattern-{self.start:%Y%m%d}"


def make_dataset(simulate: str | None, config: FraudConfig | None = None) -> SparkovDataset:
    if simulate is None:
        return SparkovDataset(config)
    if simulate == "new_pattern":
        return NewPatternDataset(config)
    raise ValueError(f"Unknown simulation '{simulate}' (available: new_pattern)")


# ---------------------------------------------------------------- the checks
@dataclass
class MonthReport:
    start: pd.Timestamp
    transactions: int
    # day 1 (no labels)
    drift: DriftResult
    alerts_per_1000: float
    baseline_alerts_per_1000: float
    # with labels
    frauds: int
    recall: float
    fraud_amount_caught: float
    savings: float
    savings_share: float
    baseline_savings_share: float

    @property
    def alert_rate_ratio(self) -> float:
        return self.alerts_per_1000 / max(self.baseline_alerts_per_1000, 1e-9)

    @property
    def early_warning(self) -> bool:
        low, high = ALERT_RATE_BAND
        return self.drift.drifted or not low <= self.alert_rate_ratio <= high

    @property
    def savings_dropped(self) -> bool:
        if self.frauds == 0:  # no fraud this month: nothing to save, nothing to judge
            return False
        return self.savings_share < self.baseline_savings_share - MAX_SAVINGS_DROP

    @property
    def needs_retraining(self) -> bool:
        return self.drift.drifted or self.savings_dropped

    def summary(self) -> str:
        return (
            f"{self.start:%Y-%m}: {self.transactions:,} transactions\n"
            f"  DAY 1 (no labels)  drifted features {self.drift.share:.0%} "
            f"(warn at {DRIFT_SHARE:.0%}): {', '.join(self.drift.drifted_columns) or 'none'}\n"
            f"                     alerts {self.alerts_per_1000:.1f} per 1000 tx "
            f"(before deployment: {self.baseline_alerts_per_1000:.1f}, "
            f"x{self.alert_rate_ratio:.2f})\n" + self._labelled()
        )

    def _labelled(self) -> str:
        head = f"  +{LABEL_DELAY_DAYS} DAYS (labels) "
        if self.frauds == 0:
            return head + "no fraud confirmed this month: performance can't be judged"
        return (
            f"{head}{self.frauds} frauds, caught {self.recall:.1%}, "
            f"fraud money stopped {self.fraud_amount_caught:.1%}\n"
            f"                     saved ${self.savings:,.0f} = {self.savings_share:.1%} of the "
            f"fraud money (before deployment: {self.baseline_savings_share:.1%})"
        )


def score(model, rows: pd.DataFrame) -> pd.DataFrame:
    """The champion's decisions, as the API would have made them (same features)."""
    return model.predict(rows[FEATURES].assign(amt=rows.amt.to_numpy()))


def check_month(
    features: pd.DataFrame,
    model,
    start: pd.Timestamp,
    end: pd.Timestamp,
    reference_end: pd.Timestamp,
    baseline: dict,
    alert_cost: float,
    report_path,
) -> MonthReport:
    month = features[(features.time >= start) & (features.time < end)].reset_index(drop=True)
    out = score(model, month)

    past = features[features.time < reference_end]
    past = past.sample(min(len(past), REFERENCE_ROWS), random_state=0)
    drift = detect_drift(past[WATCHED], month[WATCHED], report_path, DRIFT_SHARE)

    y, proba, alert, amount = month.is_fraud, out.fraud_probability, out.alert, month.amt
    quality = classification_metrics(y, proba, alert, amount)
    money = cost_metrics(y, alert, amount, alert_cost)
    return MonthReport(
        start=start,
        transactions=len(month),
        drift=drift,
        alerts_per_1000=quality["alerts_per_1000_tx"],
        baseline_alerts_per_1000=baseline["val_alerts_per_1000_tx"],
        frauds=int(y.sum()),
        recall=quality["recall"],
        fraud_amount_caught=quality["fraud_amount_caught"],
        savings=money["savings"],
        savings_share=money["savings_share"],
        baseline_savings_share=baseline["val_savings_share"],
    )


def registry() -> MlflowClient:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    return MlflowClient()


def champion_baseline(model_name: str) -> tuple[dict, pd.Timestamp]:
    """What we measured before deploying the champion, and where its training data stopped."""
    client = registry()
    mv = client.get_model_version_by_alias(model_name, CHAMPION)
    run_id = mv.tags.get("run_id") or mv.run_id
    metrics = client.get_run(run_id).data.metrics
    train_end = mv.tags.get(TRAIN_END_TAG)
    return metrics, pd.Timestamp(train_end) if train_end else FraudConfig().train_end


def champion_scorer(model, alert_cost: float):
    """Scores the current champion on a split's test month (fair gate comparison)."""

    def savings(splits) -> float:
        test = pd.read_parquet(splits.test)
        out = score(model, test)
        return cost_metrics(test.is_fraud, out.alert, test.amt, alert_cost)["savings"]

    return savings


# ------------------------------------------------------------------ the flow
@task(cache_policy=NO_CACHE)
def monitor(dataset: SparkovDataset, start: pd.Timestamp, end: pd.Timestamp):
    logger = get_run_logger()
    dataset.ingest()
    dataset.validate()
    features = build_features(dataset.transactions)
    model = load_champion(MODEL_NAME)
    baseline, reference_end = champion_baseline(MODEL_NAME)
    tag = "_new_pattern" if isinstance(dataset, NewPatternDataset) else ""
    report_path = settings.monitoring_dir / MODEL_NAME / f"drift_{start:%Y-%m}{tag}.html"
    report = check_month(
        features,
        model,
        start,
        end,
        reference_end,
        baseline,
        dataset.config.alert_cost,
        report_path,
    )
    logger.info("Champion v%s on %s", champion_version(MODEL_NAME), report.summary())
    logger.info("Drift report: %s", report_path)
    return report, model


@flow(name="fraud-monitoring", log_prints=True)
def fraud_monitoring(month: str, simulate: str | None = None) -> None:
    start = pd.Timestamp(month)
    end = start + pd.DateOffset(months=1)
    report, model = monitor(make_dataset(simulate), start, end)

    if report.early_warning:
        print("EARLY WARNING on day 1: inputs or alert rate changed; labels will tell more")
    if not report.needs_retraining:
        print(f"OK: no action needed for {month}. The champion stays.")
        return
    reasons = []
    if report.drift.drifted:
        reasons.append(f"data drift in {', '.join(report.drift.drifted_columns)}")
    if report.savings_dropped:
        reasons.append(
            f"savings {report.savings_share:.1%} vs {report.baseline_savings_share:.1%} "
            "before deployment"
        )
    print(f"RETRAINING because of {' and '.join(reasons)}")

    window = make_dataset(simulate, FraudConfig().window_ending(end))
    result = run_training(
        window,
        candidates(),
        metric="savings",
        model_name=MODEL_NAME,
        score_champion=champion_scorer(model, window.config.alert_cost),
    )
    registry().set_model_version_tag(
        MODEL_NAME, result.version, TRAIN_END_TAG, str(window.config.train_end)
    )
    print(result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Monitor one month of fraud scoring")
    parser.add_argument("--month", required=True, help="e.g. 2020-12")
    parser.add_argument("--simulate", choices=["new_pattern"], default=None)
    args = parser.parse_args()
    fraud_monitoring(args.month, args.simulate)
