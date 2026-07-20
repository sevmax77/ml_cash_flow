"""Feature engineering for the cash-flow forecasting models.

All rolling/lag features are computed causally (only using data up to and
including the current row) and grouped per business so there is no
leakage across businesses or across time.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import holidays

HORIZONS = (7, 28, 91)
LAGS = (1, 7, 14, 28)
ROLL_WINDOWS = (7, 28, 90)

_US_HOLIDAYS = holidays.US(years=range(2022, 2028))
# Normalize to midnight pd.Timestamp so `.isin()` against a datetime64 column
# matches correctly (a plain datetime.date never equals a pandas Timestamp).
_US_HOLIDAY_TIMESTAMPS = {pd.Timestamp(d) for d in _US_HOLIDAYS.keys()}

CATEGORICAL_COLS = ["industry"]

FEATURE_COLS = (
    ["dow", "dom", "month", "is_month_end", "is_holiday", "business_age_days", "balance"]
    + [f"net_cashflow_lag{lag}" for lag in LAGS]
    + [f"net_cashflow_roll_mean_{w}" for w in ROLL_WINDOWS]
    + [f"net_cashflow_roll_std_{w}" for w in ROLL_WINDOWS]
    + [f"outflow_roll_mean_{w}" for w in ROLL_WINDOWS]
    + ["expense_creep_ratio"]
    + CATEGORICAL_COLS
)


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["dow"] = df["date"].dt.dayofweek
    df["dom"] = df["date"].dt.day
    df["month"] = df["date"].dt.month
    df["is_month_end"] = df["date"].dt.is_month_end.astype(int)
    df["is_holiday"] = df["date"].isin(_US_HOLIDAY_TIMESTAMPS).astype(int)
    return df


def add_business_age(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    start = df.groupby("business_id")["date"].transform("min")
    df["business_age_days"] = (df["date"] - start).dt.days
    return df


def add_lag_and_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["business_id", "date"]).reset_index(drop=True)
    g = df.groupby("business_id")

    for lag in LAGS:
        df[f"net_cashflow_lag{lag}"] = g["net_cashflow"].shift(lag)

    for window in ROLL_WINDOWS:
        minp = max(3, window // 4)
        df[f"net_cashflow_roll_mean_{window}"] = g["net_cashflow"].transform(
            lambda s, w=window, m=minp: s.rolling(w, min_periods=m).mean()
        )
        df[f"net_cashflow_roll_std_{window}"] = g["net_cashflow"].transform(
            lambda s, w=window, m=minp: s.rolling(w, min_periods=m).std()
        )
        df[f"outflow_roll_mean_{window}"] = g["outflow"].transform(
            lambda s, w=window, m=minp: s.rolling(w, min_periods=m).mean()
        )

    df["expense_creep_ratio"] = df["outflow_roll_mean_28"] / df["outflow_roll_mean_90"].replace(0, np.nan)
    return df


def add_future_targets(df: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """Add two forms of forecasting target per horizon H:

    - `future_net_sum_h{H}`: cumulative net cash flow over the *next* H days
      (the quantity we actually train models on - see models.py for why we
      model this bounded, roughly-stationary delta rather than the raw
      account balance level).
    - `target_balance_h{H}` = current balance + future_net_sum_h{H}: the
      projected ending balance H days ahead, used as the evaluation ground
      truth and for reconstructing a human-readable forecast.

    Also adds `min_balance_next_h{H}`, the lowest the balance dips over
    [1..H] - the operationally-meaningful "will I run out of cash" signal
    used for the shortfall-alert business metric in evaluate.py.
    """
    df = df.sort_values(["business_id", "date"]).reset_index(drop=True)
    df["_csum"] = df.groupby("business_id")["net_cashflow"].cumsum()
    g_csum = df.groupby("business_id")["_csum"]

    for h in horizons:
        future_sum = g_csum.shift(-h) - df["_csum"]
        df[f"future_net_sum_h{h}"] = future_sum
        df[f"target_balance_h{h}"] = df["balance"] + future_sum

    df = df.drop(columns="_csum")

    # Forward-looking minimum balance over the next h days (reverse rolling min).
    rev = df.iloc[::-1]
    for h in horizons:
        min_future = (
            rev.groupby("business_id")["balance"]
            .transform(lambda s, w=h: s.shift(1).rolling(w, min_periods=1).min())
        )
        df[f"min_balance_next_h{h}"] = min_future.iloc[::-1].values

    return df


def build_feature_frame(transactions: pd.DataFrame, business_meta: pd.DataFrame) -> pd.DataFrame:
    df = transactions.merge(
        business_meta[["business_id", "is_cold_start", "has_expense_creep"]], on="business_id", how="left"
    )
    df = add_calendar_features(df)
    df = add_business_age(df)
    df = add_lag_and_rolling_features(df)
    df = add_future_targets(df)
    df["industry"] = df["industry"].astype("category")
    return df
