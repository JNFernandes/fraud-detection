"""Why was this transaction flagged? SHAP values, turned into plain-language reasons.

A SHAP value says how much one feature pushed one transaction's score up or down,
compared with an average transaction. They add up exactly:

    base value + sum of the feature contributions = the model's raw score (log-odds)

- LightGBM computes exact SHAP values itself (TreeSHAP, `pred_contrib=True`).
- Logistic regression is linear, so each contribution is simply coefficient x scaled value.

The contributions explain the model's score. The calibrator only re-maps that score
monotonically (higher score → never lower probability), so the reasons stay valid.
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

BASE = "base_value"


def contributions(estimator, X: pd.DataFrame) -> pd.DataFrame:
    """One row per transaction, one column per feature (+ base_value), in log-odds."""
    if hasattr(estimator, "booster_"):  # LightGBM: exact TreeSHAP
        values = estimator.booster_.predict(X, pred_contrib=True)
        return pd.DataFrame(values, columns=[*X.columns, BASE], index=X.index)
    if isinstance(estimator, Pipeline):  # imputer → scaler → logistic regression
        return _linear_contributions(estimator, X)
    raise TypeError(f"Cannot explain a {type(estimator).__name__}")


def _linear_contributions(pipe: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    imputer, scaler, logistic = (step for _, step in pipe.steps)
    z = scaler.transform(imputer.transform(X))  # standardized: mean 0 on the training data
    parts = z * logistic.coef_[0]
    out = pd.DataFrame(parts[:, : X.shape[1]], columns=X.columns, index=X.index)
    if imputer.indicator_ is not None:  # "was missing" columns belong to their feature
        for k, j in enumerate(imputer.indicator_.features_):
            out.iloc[:, j] += parts[:, X.shape[1] + k]
    out[BASE] = logistic.intercept_[0]
    return out


def global_importance(contrib: pd.DataFrame) -> pd.Series:
    """Mean |SHAP| per feature: how much each feature moves scores, on average."""
    return contrib.drop(columns=BASE).abs().mean().sort_values(ascending=False)


# ----------------------------------------------------------------- the reasons
def describe(feature: str, value: float) -> str:
    """One feature value in words a fraud analyst understands."""
    missing = value is None or (isinstance(value, float) and np.isnan(value))
    if feature.startswith("cat_"):
        category = feature.removeprefix("cat_").replace("_", " ")
        return f"category: {category}" if value == 1 else f"not a {category} purchase"
    if missing:
        return {
            "amt_vs_median": "first purchase on this card (no history yet)",
            "amt_zscore": "too little history to know this card's usual amount",
            "hours_since_prev": "first purchase on this card",
            "spent_24h_vs_usual": "no spending history yet",
        }.get(feature, f"{feature} unknown")
    texts = {
        "log_amt": lambda v: f"amount ${np.expm1(v):,.0f}",
        "amt_vs_median": lambda v: f"amount {v:.1f}x this card's usual",
        "amt_zscore": lambda v: f"amount {v:+.1f} std devs from this card's average",
        "hours_since_prev": lambda v: (
            f"{v * 60:.0f} min after the previous purchase"
            if v < 1
            else f"{v:.1f} h after the previous purchase"
        ),
        "tx_count_1h": lambda v: f"{v:.0f} purchase(s) in the previous hour",
        "tx_count_24h": lambda v: f"{v:.0f} purchase(s) in the previous 24 h",
        "spent_1h": lambda v: f"${v:,.0f} spent in the previous hour",
        "spent_24h": lambda v: f"${v:,.0f} spent in the previous 24 h",
        "spent_24h_vs_usual": lambda v: f"spending in 24 h {v:.1f}x this card's usual day",
        "new_category": lambda v: (
            "first purchase ever in this category"
            if v == 1
            else "a category this card already uses"
        ),
        "new_merchant": lambda v: (
            "first purchase at this merchant" if v == 1 else "a merchant this card already knows"
        ),
        "card_age_days": lambda v: f"card history of {v:.0f} days",
        "hour": lambda v: f"at {v:02.0f}h",
        "is_night": lambda v: "at night (22:00-04:00)" if v == 1 else "during the day",
        "customer_age": lambda v: f"customer aged {v:.0f}",
    }
    return texts[feature](value) if feature in texts else f"{feature} = {value:.2f}"


def reasons(
    features: pd.Series, contrib: pd.Series, top: int = 3, min_impact: float = 0.01
) -> list[dict]:
    """The `top` features that pushed THIS transaction towards fraud, strongest first.

    Contributions below `min_impact` (log-odds) are noise, not reasons, and are left out.
    """
    pushes = contrib.drop(BASE, errors="ignore")
    pushes = pushes[pushes > min_impact].sort_values(ascending=False).head(top)
    return [
        {"feature": f, "reason": describe(f, features[f]), "impact": round(float(c), 3)}
        for f, c in pushes.items()
    ]
