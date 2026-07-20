"""Baseline and global LightGBM quantile forecasting models.

Design rationale (see docs/01_design_document.md for the full write-up):
- A *global* model (one model trained across all businesses, with business-
  level features) is used instead of one model per business, so new/low-
  history businesses immediately benefit from patterns learned across the
  whole portfolio (a standard approach since the M5 forecasting
  competition), and so we operate/monitor a handful of models instead of
  thousands.
- Quantile (probabilistic) regression instead of a single point forecast,
  because the coaching feature needs to reason about *risk* ("could you
  run short of cash"), not just an expected value.
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

QUANTILES = (0.1, 0.5, 0.9)


def seasonal_naive_forecast(df: pd.DataFrame, horizon: int) -> pd.Series:
    """Baseline: assume the trailing 28-day average daily net cash flow
    continues for the next `horizon` days (a drift-adjusted naive forecast -
    the standard, hard-to-beat baseline in time-series forecasting
    literature, e.g. the M-competitions)."""
    return df["balance"] + horizon * df["net_cashflow_roll_mean_28"].fillna(0.0)


@dataclass
class QuantileModelSet:
    horizon: int
    quantiles: tuple
    models: dict  # quantile -> Booster

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        q_order = sorted(self.models.keys())
        raw = np.column_stack([self.models[q].predict(X) for q in q_order])
        raw.sort(axis=1)  # enforce monotonic quantiles (fixes "quantile crossing")
        cols = [f"q{int(q * 100)}" for q in q_order]
        return pd.DataFrame(raw, columns=cols, index=X.index)


def train_quantile_models(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    categorical_cols: list[str],
    horizon: int,
    quantiles: tuple = QUANTILES,
    seed: int = 42,
) -> QuantileModelSet:
    X = train_df[feature_cols]
    y = train_df[target_col]
    models = {}
    for q in quantiles:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            verbosity=-1,
        )
        model.fit(X, y, categorical_feature=categorical_cols)
        models[q] = model
    return QuantileModelSet(horizon=horizon, quantiles=quantiles, models=models)


def feature_importance_table(model_set: QuantileModelSet, feature_cols: list[str]) -> pd.DataFrame:
    """Average gain-based feature importance across the quantile models
    (using the median/q0.5 model as the primary reference)."""
    ref_model = model_set.models[0.5]
    importances = ref_model.booster_.feature_importance(importance_type="gain")
    out = pd.DataFrame({"feature": feature_cols, "gain": importances})
    out["gain_pct"] = 100 * out["gain"] / out["gain"].sum()
    return out.sort_values("gain_pct", ascending=False).reset_index(drop=True)


def conformal_calibrate(y_true_cal: np.ndarray, q_lo_cal: np.ndarray, q_hi_cal: np.ndarray, alpha: float = 0.2) -> float:
    """Split-conformal calibration for a quantile interval (Conformalized
    Quantile Regression, Romano, Patterson & Candes 2019). Raw LightGBM
    quantile-regression intervals are frequently miscalibrated (each
    quantile is optimized independently, with no guarantee the resulting
    interval hits its nominal coverage). CQR fixes this with a single
    scalar correction learned on a held-out calibration slice:

        margin Q = the (1-alpha) quantile of the "conformity scores"
                   max(q_lo(x) - y, y - q_hi(x))
        final interval = [q_lo(x) - Q, q_hi(x) + Q]

    This guarantees ~(1-alpha) marginal coverage on exchangeable data; for
    time series this is an approximation (data isn't strictly exchangeable)
    but is a standard, cheap, and effective practical fix - see
    docs/04_evaluation_and_model_choice.md.
    """
    scores = np.maximum(q_lo_cal - y_true_cal, y_true_cal - q_hi_cal)
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level))

