"""Training pipeline: the platform's standard flow with this project's dataset and models.

The gate compares models on `savings`: dollars saved on the test months compared with
having no model (stolen money stopped, minus the cost of every alert).

Run:  uv run python -m fraud_detection.pipeline
"""

import logging

from mlops_platform.pipelines.training import run_training
from prefect import flow

from fraud_detection.dataset import SparkovDataset
from fraud_detection.models import LightGBMModel, LogisticModel

MODEL_NAME = "fraud_detection"  # the name in the MLflow model registry


def candidates() -> list:
    return [
        LogisticModel("logistic"),  # the baseline to beat
        LogisticModel("logistic_balanced", {"class_weight": "balanced"}),
        LightGBMModel("lightgbm"),
        # Same trees, but each fraud counts ~190x more during training (0.5 % positives)
        LightGBMModel("lightgbm_balanced", {"class_weight": "balanced"}),
    ]


@flow(name="fraud-training", log_prints=True)
def fraud_training(metric: str = "savings", min_delta: float = 0.0) -> None:
    result = run_training(
        SparkovDataset(),
        candidates(),
        metric=metric,
        min_delta=min_delta,
        model_name=MODEL_NAME,
    )
    print(result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    fraud_training()
