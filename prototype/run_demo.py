"""End-to-end demo: generate data -> engineer features -> train baseline &
LightGBM quantile models -> backtest -> generate coaching tips -> save
plots + a metrics report.

Run:
    python run_demo.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.generate_data import generate_portfolio
from src.features import build_feature_frame, FEATURE_COLS, CATEGORICAL_COLS, HORIZONS
from src.models import seasonal_naive_forecast, train_quantile_models, feature_importance_table, conformal_calibrate
from src.evaluate import evaluate_forecast, shortfall_alert_metrics
from src.coaching_rules import generate_tip

OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

CQR_ALPHA = 0.2  # target 80% interval coverage


def time_split_three(df: pd.DataFrame, target_col: str, train_frac: float = 0.65, cal_frac: float = 0.15):
    """Walk-forward split into train / calibration / test, in that
    chronological order. Never a random split - this is time-series data
    and a random split would leak future information into training.
    The calibration slice is used only for conformal interval calibration,
    never for fitting the quantile regressors themselves."""
    valid = df.dropna(subset=[target_col]).sort_values("date")
    n = len(valid)
    train_end = int(n * train_frac)
    cal_end = int(n * (train_frac + cal_frac))
    train = valid.iloc[:train_end]
    cal = valid.iloc[train_end:cal_end]
    test = valid.iloc[cal_end:]
    return train, cal, test


def main():
    print("1. Generating synthetic portfolio...")
    tx, meta = generate_portfolio()
    print(f"   {meta.shape[0]} businesses, {tx.shape[0]:,} transaction-days")

    print("2. Engineering features...")
    df = build_feature_frame(tx, meta)

    metrics_report = {"horizons": {}}
    model_sets = {}
    conformal_margins = {}

    for h in HORIZONS:
        delta_col = f"future_net_sum_h{h}"  # what we actually train on (bounded, ~stationary)
        balance_col = f"target_balance_h{h}"  # what we evaluate/report in (human-readable $)
        train, cal, test = time_split_three(df, delta_col)
        print(
            f"3. Horizon {h}d - train={len(train):,} rows, cal={len(cal):,} rows, "
            f"test={len(test):,} rows (walk-forward split)"
        )

        # Train quantile regressors on the DELTA (future cumulative net cash
        # flow), not the raw balance level: tree models struggle to learn
        # "large base value + small correction" targets because they'd need
        # very fine, value-proportional splits on the base itself. Modelling
        # the bounded delta and adding the current balance back afterwards
        # is the standard time-series fix (model the differenced/stationary
        # series, not the level) - see docs/04_evaluation_and_model_choice.md.
        model_set = train_quantile_models(train, list(FEATURE_COLS), delta_col, CATEGORICAL_COLS, horizon=h)
        model_sets[h] = model_set

        # --- Conformal calibration on the held-out `cal` slice ---
        preds_cal = model_set.predict(cal[list(FEATURE_COLS)])
        margin = conformal_calibrate(
            cal[delta_col].values, preds_cal["q10"].values, preds_cal["q90"].values, alpha=CQR_ALPHA
        )
        conformal_margins[h] = margin

        # --- Reconstruct balance-level forecasts on the test slice ---
        preds_test_delta = model_set.predict(test[list(FEATURE_COLS)])
        preds_test = pd.DataFrame(
            preds_test_delta.values + test["balance"].values.reshape(-1, 1),
            columns=preds_test_delta.columns,
            index=preds_test_delta.index,
        )
        preds_test["q10"] -= margin
        preds_test["q90"] += margin

        lgbm_metrics = evaluate_forecast(test[balance_col], preds_test)

        naive_pred = seasonal_naive_forecast(test, h)
        naive_wape = float(
            np.sum(np.abs(test[balance_col].values - naive_pred.values)) / np.sum(np.abs(test[balance_col].values))
        )

        min_bal_col = f"min_balance_next_h{h}"
        shortfall = None
        if min_bal_col in test.columns and test[min_bal_col].notna().any():
            valid_mask = test[min_bal_col].notna()
            shortfall = shortfall_alert_metrics(test.loc[valid_mask, min_bal_col], preds_test.loc[valid_mask, "q10"])

        importances = feature_importance_table(model_set, list(FEATURE_COLS))

        metrics_report["horizons"][h] = {
            "n_train": len(train),
            "n_cal": len(cal),
            "n_test": len(test),
            "conformal_margin": margin,
            "lightgbm_quantile": lgbm_metrics,
            "seasonal_naive_wape_q50": naive_wape,
            "shortfall_alert_metrics": shortfall,
            "top_features": importances.head(8).to_dict(orient="records"),
        }
        print(f"   LightGBM WAPE(q50)={lgbm_metrics['wape_q50']:.3f} vs naive WAPE={naive_wape:.3f}")
        print(f"   80% interval coverage={lgbm_metrics['coverage_80pct_interval']:.2f} (conformal margin=${margin:,.0f})")

    with open(OUTPUT_DIR / "metrics_summary.json", "w") as f:
        json.dump(metrics_report, f, indent=2, default=str)
    _write_metrics_markdown(metrics_report, OUTPUT_DIR / "metrics_summary.md")

    print("4. Generating coaching tips + fan charts for sample businesses...")
    latest = df.sort_values("date").groupby("business_id").tail(1).copy()

    # Live-serving forecast: same reconstruction as the backtest (delta
    # model + current balance + conformal margin), applied to each
    # business's most recent row - this is exactly what the batch scoring
    # job would compute in production (see docs/01_design_document.md).
    for h in HORIZONS:
        preds_delta = model_sets[h].predict(latest[list(FEATURE_COLS)])
        margin = conformal_margins[h]
        latest[f"q10_h{h}"] = preds_delta["q10"].values + latest["balance"].values - margin
        latest[f"q50_h{h}"] = preds_delta["q50"].values + latest["balance"].values
        latest[f"q90_h{h}"] = preds_delta["q90"].values + latest["balance"].values + margin

    established_healthy = latest[~latest["is_cold_start"] & ~latest["has_expense_creep"]].sort_values(
        "balance", ascending=False
    )
    at_risk_candidates = latest[latest["q10_h28"] < 0]
    creep_candidates = latest[latest["has_expense_creep"] & (latest["q10_h28"] >= 0)]
    cold_start_candidates = latest[latest["is_cold_start"]]

    sample_ids = []
    if len(established_healthy):
        sample_ids.append(("healthy_established", established_healthy.iloc[0]["business_id"]))
    if len(at_risk_candidates):
        sample_ids.append(("at_risk", at_risk_candidates.iloc[0]["business_id"]))
    elif len(creep_candidates):
        sample_ids.append(("expense_creep", creep_candidates.iloc[0]["business_id"]))
    if len(cold_start_candidates):
        sample_ids.append(("cold_start", cold_start_candidates.iloc[0]["business_id"]))

    tips_report = []
    for label, biz_id in sample_ids:
        row = latest[latest["business_id"] == biz_id].iloc[0].to_dict()
        tip = generate_tip(row)
        tips_report.append(
            {
                "label": label,
                "business_id": biz_id,
                "industry": row["industry"],
                "business_age_days": int(row["business_age_days"]),
                "current_balance": round(float(row["balance"]), 2),
                "forecast": {
                    f"h{h}": {
                        "q10": round(float(row[f"q10_h{h}"]), 2),
                        "q50": round(float(row[f"q50_h{h}"]), 2),
                        "q90": round(float(row[f"q90_h{h}"]), 2),
                    }
                    for h in HORIZONS
                },
                "tip": tip.__dict__,
            }
        )
        _plot_fan_chart(df, biz_id, row, label)

    with open(OUTPUT_DIR / "coaching_tips_demo.json", "w") as f:
        json.dump(tips_report, f, indent=2, default=str)

    print(f"Done. Outputs written to {OUTPUT_DIR}")


def _plot_fan_chart(df: pd.DataFrame, business_id: str, latest_row: dict, label: str):
    hist = df[df["business_id"] == business_id].sort_values("date").tail(120)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(hist["date"], hist["balance"], color="#1f77b4", label="Actual balance (last 120d)")

    anchor_date = latest_row["date"]
    horizons = [0] + list(HORIZONS)
    q10 = [latest_row["balance"]] + [latest_row[f"q10_h{h}"] for h in HORIZONS]
    q50 = [latest_row["balance"]] + [latest_row[f"q50_h{h}"] for h in HORIZONS]
    q90 = [latest_row["balance"]] + [latest_row[f"q90_h{h}"] for h in HORIZONS]
    fdates = [anchor_date + pd.Timedelta(days=h) for h in horizons]

    ax.plot(fdates, q50, color="#d62728", marker="o", label="Forecast (median)")
    ax.fill_between(fdates, q10, q90, color="#d62728", alpha=0.2, label="10-90% range")
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_title(f"{business_id} ({label}) - cash balance forecast")
    ax.set_ylabel("Balance ($)")
    ax.legend(loc="best", fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"fan_chart_{label}.png", dpi=130)
    plt.close(fig)


def _write_metrics_markdown(report: dict, path: Path):
    lines = [
        "# Prototype backtest results",
        "",
        "Auto-generated by `run_demo.py` - real numbers from the synthetic-data run (not illustrative placeholders).",
        "Models are trained on the bounded delta target and conformal-calibrated on a held-out slice; see "
        "`docs/04_evaluation_and_model_choice.md`.",
        "",
        "| Horizon | Test rows | LightGBM WAPE (q50) | Seasonal-naive WAPE | 80% interval coverage | Pinball loss (q50) | Conformal margin |",
        "|---|---|---|---|---|---|---|",
    ]
    for h, d in report["horizons"].items():
        lg = d["lightgbm_quantile"]
        lines.append(
            f"| {h}d | {d['n_test']:,} | {lg['wape_q50']:.3f} | {d['seasonal_naive_wape_q50']:.3f} "
            f"| {lg['coverage_80pct_interval']:.2f} | {lg['pinball_q50']:.1f} | ${d['conformal_margin']:,.0f} |"
        )

    lines += [
        "",
        "## Shortfall-alert metric (q10 endpoint forecast vs. actual min-balance-in-window < 0)",
        "",
        "| Horizon | Precision | Recall | Base rate (actual risk) |",
        "|---|---|---|---|",
    ]
    for h, d in report["horizons"].items():
        s = d["shortfall_alert_metrics"]
        if s:
            lines.append(f"| {h}d | {s['precision']:.2f} | {s['recall']:.2f} | {s['base_rate_actual_risk']:.2f} |")

    max_h = max(report["horizons"])
    lines += [
        "",
        f"## Top features ({max_h}-day horizon, gain-based importance)",
        "",
        "| Feature | Gain % |",
        "|---|---|",
    ]
    for feat in report["horizons"][max_h]["top_features"]:
        lines.append(f"| {feat['feature']} | {feat['gain_pct']:.1f}% |")

    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
