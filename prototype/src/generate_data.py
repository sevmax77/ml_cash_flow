"""Synthetic small-business transaction & cash-flow data generator.

Simulates daily inflow/outflow/balance history for a portfolio of small
businesses across a few industries, with realistic weekday/monthly
seasonality, slow trend, receivables (accounts-receivable) collection lag,
lumpy B2B invoices, and occasional "expense creep". This lets us validate
the forecasting + coaching pipeline end-to-end without needing real
(sensitive) financial data - see docs/01_design_document.md for why a
synthetic-data-first approach is the right early step.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

INDUSTRIES = ["retail", "professional_services", "hospitality", "trades_construction"]

# Weekday revenue multipliers per industry (Mon=0 ... Sun=6)
WEEKDAY_REVENUE_PROFILE = {
    "retail": np.array([0.85, 0.85, 0.90, 0.95, 1.15, 1.40, 1.30]),
    "professional_services": np.array([1.15, 1.20, 1.20, 1.15, 0.90, 0.10, 0.05]),
    "hospitality": np.array([0.70, 0.70, 0.80, 0.95, 1.30, 1.60, 1.50]),
    "trades_construction": np.array([1.10, 1.15, 1.15, 1.10, 0.95, 0.20, 0.05]),
}

# Share of revenue collected with a delay (accounts-receivable) rather than
# same-day (card/cash) - trades & professional services invoice and wait.
RECEIVABLE_SHARE = {
    "retail": 0.05,
    "professional_services": 0.65,
    "hospitality": 0.05,
    "trades_construction": 0.55,
}

# Variable cost (COGS) as a share of revenue, paid ~same-day.
COGS_RATIO = {
    "retail": 0.55,
    "professional_services": 0.15,
    "hospitality": 0.42,
    "trades_construction": 0.38,
}

RNG_SEED = 42


def _month_seasonality(month: np.ndarray, industry: str) -> np.ndarray:
    """Multiplicative monthly seasonality factor per industry."""
    if industry == "retail":
        return 1.0 + 0.35 * np.isin(month, [11, 12]) - 0.15 * np.isin(month, [1, 2])
    if industry == "hospitality":
        return 1.0 + 0.25 * np.isin(month, [6, 7, 8]) - 0.10 * np.isin(month, [1, 2])
    if industry == "professional_services":
        return 1.0 - 0.20 * np.isin(month, [12]) + 0.10 * np.isin(month, [3, 4])
    if industry == "trades_construction":
        return 1.0 + 0.20 * np.isin(month, [5, 6, 7, 8, 9]) - 0.25 * np.isin(month, [12, 1])
    return np.ones_like(month, dtype=float)


def generate_portfolio(
    n_businesses: int = 60,
    history_days: int = 730,
    n_cold_start: int = 10,
    cold_start_days: int = 75,
    end_date: str = "2026-07-10",
    seed: int = RNG_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a synthetic portfolio of small-business daily cash-flow history.

    Returns
    -------
    transactions : DataFrame[business_id, date, industry, inflow, outflow,
        net_cashflow, balance]
    business_meta : DataFrame[business_id, industry, start_date, is_cold_start,
        size_factor, has_expense_creep]
    """
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(end_date)
    all_tx = []
    meta_rows = []

    for biz_idx in range(n_businesses):
        business_id = f"biz_{biz_idx:03d}"
        industry = INDUSTRIES[biz_idx % len(INDUSTRIES)]
        is_cold_start = biz_idx < n_cold_start
        n_days = cold_start_days if is_cold_start else history_days
        start = end - pd.Timedelta(days=n_days - 1)
        dates = pd.date_range(start, end, freq="D")

        size_factor = rng.lognormal(mean=np.log(1200), sigma=0.5)
        trend = np.clip(rng.normal(loc=0.0002, scale=0.0006), -0.0015, 0.0025)
        noise_sigma = rng.uniform(0.12, 0.28)

        dow = dates.dayofweek.values
        month = dates.month.values
        t = np.arange(n_days)

        weekday_mult = WEEKDAY_REVENUE_PROFILE[industry][dow]
        month_mult = _month_seasonality(month, industry)
        trend_mult = (1 + trend) ** t
        noise = rng.lognormal(mean=0.0, sigma=noise_sigma, size=n_days)

        # Occasional large lumpy invoices for B2B-style industries.
        lumpy = np.zeros(n_days)
        if industry in ("professional_services", "trades_construction"):
            n_lumps = rng.poisson(n_days / 45)
            n_lumps = min(n_lumps, n_days)
            lump_days = rng.choice(n_days, size=n_lumps, replace=False)
            lumpy[lump_days] = size_factor * rng.uniform(2.5, 6.0, size=n_lumps)

        # Some businesses have a slowly rising extra cost ("expense creep") -
        # gives the model and coaching rules something meaningful to catch.
        has_expense_creep = rng.random() < 0.25
        creep = (
            np.linspace(0, size_factor * rng.uniform(0.25, 0.6), n_days)
            if has_expense_creep
            else np.zeros(n_days)
        )

        revenue_earned = size_factor * weekday_mult * month_mult * trend_mult * noise + lumpy

        receivable_share = RECEIVABLE_SHARE[industry]
        same_day_revenue = revenue_earned * (1 - receivable_share)
        receivable_revenue = revenue_earned * receivable_share

        # Receivables collected after a lag (gamma-distributed, ~15-45 days).
        lag_days = rng.gamma(shape=4.0, scale=7.0, size=n_days).astype(int).clip(5, 75)
        collected = np.zeros(n_days + 90)
        collected[:n_days] += same_day_revenue
        for i in range(n_days):
            collected[i + lag_days[i]] += receivable_revenue[i]
        inflow = collected[:n_days]

        cogs = revenue_earned * COGS_RATIO[industry] * rng.lognormal(0.0, 0.05, n_days)
        payroll_base = size_factor * rng.uniform(0.35, 0.55)
        payroll = np.where((dates.day.values == 1) | (dates.day.values == 15), payroll_base * 14, 0.0)
        rent = np.where(dates.day.values == 1, size_factor * rng.uniform(2.5, 5.0), 0.0)
        one_off = rng.poisson(1 / 40, n_days) * size_factor * rng.uniform(1.0, 3.0, n_days)

        outflow = cogs + payroll + rent + one_off + creep
        net_cashflow = inflow - outflow

        starting_balance = rng.uniform(4000, 35000)
        balance = starting_balance + np.cumsum(net_cashflow)

        biz_df = pd.DataFrame(
            {
                "business_id": business_id,
                "date": dates,
                "industry": industry,
                "inflow": inflow,
                "outflow": outflow,
                "net_cashflow": net_cashflow,
                "balance": balance,
            }
        )
        all_tx.append(biz_df)
        meta_rows.append(
            {
                "business_id": business_id,
                "industry": industry,
                "start_date": start,
                "is_cold_start": is_cold_start,
                "size_factor": size_factor,
                "has_expense_creep": has_expense_creep,
            }
        )

    transactions = pd.concat(all_tx, ignore_index=True)
    business_meta = pd.DataFrame(meta_rows)
    return transactions, business_meta
