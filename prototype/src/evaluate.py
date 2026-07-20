"""Backtesting & evaluation utilities for the cash-flow forecasting models.

Deliberately includes both *statistical* accuracy metrics and a
*business-relevant* decision metric - this split is the core of "evaluation
literacy": a model can have great WAPE/pinball loss and still be useless
(or harmful) for the actual coaching decision if it isn't well calibrated
where it matters (the tails), so we evaluate both.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    diff = y_true - y_pred
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1) * diff)))


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error - robust to near-zero actuals;
    the standard aggregate accuracy metric in retail/finance forecasting
    (e.g. Amazon's M5 competition benchmark)."""
    return float(np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true)))


def coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def evaluate_forecast(y_true: pd.Series, preds: pd.DataFrame) -> dict:
    """`preds` must have columns q10, q50, q90."""
    yt = y_true.values
    return {
        "n_obs": int(len(yt)),
        "wape_q50": wape(yt, preds["q50"].values),
        "pinball_q10": pinball_loss(yt, preds["q10"].values, 0.1),
        "pinball_q50": pinball_loss(yt, preds["q50"].values, 0.5),
        "pinball_q90": pinball_loss(yt, preds["q90"].values, 0.9),
        "coverage_80pct_interval": coverage(yt, preds["q10"].values, preds["q90"].values),
    }


def shortfall_alert_metrics(y_true_will_dip_negative: pd.Series, q10_pred: pd.Series) -> dict:
    """Precision/recall for flagging "you may run short of cash" using the
    q10 (cautious-scenario) forecast crossing below zero, compared against
    whether the business's actual balance dipped below zero at any point
    in the horizon window. This is the metric a CFO/advisor actually cares
    about - distinct from, and complementary to, generic point-forecast
    accuracy."""
    predicted_risk = (q10_pred < 0).values
    actual_risk = (y_true_will_dip_negative < 0).values
    tp = int(np.sum(predicted_risk & actual_risk))
    fp = int(np.sum(predicted_risk & ~actual_risk))
    fn = int(np.sum(~predicted_risk & actual_risk))
    tn = int(np.sum(~predicted_risk & ~actual_risk))
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    return {
        "precision": precision,
        "recall": recall,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "base_rate_actual_risk": float(np.mean(actual_risk)),
    }
