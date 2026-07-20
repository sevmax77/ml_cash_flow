# Sample System Outputs — What Each Stage Actually Produces

*All values below are illustrative (invented for a fictional café, "Maria's Kitchen," and a few synthetic peers) so they can be shown in a deck without exposing real tenant data. They are shaped to match the actual prototype's output format (see `prototype/outputs/coaching_tips_demo.json` and `prototype/outputs/metrics_summary.md`, which contain real numbers from the synthetic-data prototype run) — this document extends that same format to the pieces the current prototype doesn't yet implement (Model Monitor, Clarify, CloudWatch/QuickSight, the LLM phrasing step, model cards).*

Organized by pipeline stage so you can jump straight to whichever slide you're presenting.

---

## 1. Forecast output (Section 4 pipeline, step 5 — batch scoring → DynamoDB)

Per-tenant, per-horizon probabilistic forecast, as written to the DynamoDB forecast store:

```json
{
  "tenant_id": "biz_00842",
  "business_name": "Maria's Kitchen",
  "industry": "food_service",
  "business_age_days": 612,
  "as_of_date": "2026-07-19",
  "current_balance": 14320.55,
  "forecast": {
    "h7":  { "q10": 11480.10, "q50": 13260.40, "q90": 15040.90 },
    "h28": { "q10": 6120.75,  "q50": 10870.20, "q90": 15230.60 },
    "h91": { "q10": -3450.30, "q50": 9640.80,  "q90": 22110.50 }
  },
  "model_used": "global_lightgbm_quantile_v14",
  "calibration": "conformal_v3_2026-07-01",
  "generated_at": "2026-07-19T02:14:07Z"
}
```

**13-week chart** (what the "progressive disclosure" view renders from the JSON above):

```mermaid
xychart-beta
    title "Maria's Kitchen — 13-Week Cash Balance Forecast"
    x-axis [Wk1, Wk2, Wk3, Wk4, Wk5, Wk6, Wk7, Wk8, Wk9, Wk10, Wk11, Wk12, Wk13]
    y-axis "Balance ($)" -5000 --> 25000
    line [15040, 14200, 13600, 15230, 14800, 13900, 12500, 11800, 12900, 13500, 14100, 14900, 15200]
    line [13260, 12100, 11400, 10870, 10500, 9800, 9200, 9600, 10100, 10400, 10800, 11200, 11900]
    line [11480, 9600, 7800, 6120, 4200, 2100, -800, -1900, -2600, -3100, -3450, -2900, -1800]
```
*(Top line = P90 best case, middle = P50 expected, bottom = P10 cautious case — this is the chart behind the "10-second traffic light.")*

---

## 2. Mobile app — traffic light + tip cards (Section 4, user impact)

```
┌─────────────────────────────────────┐
│  Maria's Kitchen              🟡 WATCH │
│  Cash position: $14,320               │
│                                        │
│  Tap for 13-week chart  ▸              │
└─────────────────────────────────────┘

┌─────────────────────────────────────┐
│  ⚠️  Cash cushion looks tight around   │
│      Aug 5                             │
│                                        │
│  Why: Client "Northside Bistro" has    │
│  paid 12–18 days late in each of the   │
│  last 4 invoices. Our models suggest   │
│  a ~1-in-10 chance your balance dips   │
│  below zero in the next 4 weeks.       │
│                                        │
│  ▸ Send a payment reminder to          │
│    Northside Bistro                    │
│  ▸ Offer a 2% early-payment discount   │
│                                        │
│  This is guidance, not licensed        │
│  financial advice.                     │
└─────────────────────────────────────┘

┌─────────────────────────────────────┐
│  💡 You're on track for a surplus     │
│                                        │
│  Why: Seasonal summer revenue is       │
│  projected to leave about $6,200       │
│  sitting idle for the next 60 days.    │
│                                        │
│  ▸ Consider a sweep into an interest-  │
│    bearing account                     │
│  ▸ Or pre-pay a September vendor       │
│    invoice for their early-bird rate   │
└─────────────────────────────────────┘
```

---

## 3. Structured triggers — tip engine output (Section 1, step 5)

This is the deterministic, fact-complete JSON the tip engine (Lambda) produces from forecast + diagnostics + the receivables-latency model. Nothing here is written by an LLM — every field is a typed value from rules/models. This is what gets handed to the LLM phrasing step as locked slots.

```json
[
  {
    "trigger_type": "deficit_warning",
    "tenant_id": "biz_00842",
    "buffer_days_required": 30,
    "days_to_breach": 18,
    "breach_date": "2026-08-05",
    "confidence": "q10 scenario (~10% likelihood)",
    "severity": "watch"
  },
  {
    "trigger_type": "receivable_latency",
    "tenant_id": "biz_00842",
    "client_id": "cli_1123",
    "client_name": "Northside Bistro",
    "predicted_late_days": 14,
    "late_probability": 0.92,
    "model": "receivables_deepar_v2",
    "invoice_id": "INV-4471",
    "invoice_amount": 3200.00
  },
  {
    "trigger_type": "concentration_risk",
    "tenant_id": "biz_00842",
    "client_id": "cli_1123",
    "client_name": "Northside Bistro",
    "share_of_next_period_cash": 0.61,
    "period": "h28"
  },
  {
    "trigger_type": "surplus_opportunity",
    "tenant_id": "biz_00842",
    "surplus_amount": 6200.00,
    "idle_days": 60,
    "window_start": "2026-08-15"
  }
]
```

---

## 4. LLM phrasing step — grounded/constrained generation (Section 1, step 5)

**Prompt sent to the Bedrock-hosted model** (facts locked as variables, not left for the model to infer):

```text
SYSTEM:
You are rewording a pre-approved financial coaching template for tone and
readability only. You must NOT invent, alter, round, or omit any numbers,
dates, names, or IDs supplied below. You must NOT use directive language
("you must", "you need to") — always hedge ("our models suggest",
"forecasts show"). Output must remain a single short paragraph plus one
or two action bullets, matching the template's structure.

LOCKED FACTS (verbatim, do not alter):
  buffer_days_required = 30
  days_to_breach = 18
  breach_date = 2026-08-05
  client_name = "Northside Bistro"
  predicted_late_days = 14
  late_probability = 0.92
  confidence = "q10 scenario (~10% likelihood)"

BASE TEMPLATE (advisor-approved):
  "Your cash cushion may fall below your {buffer_days_required}-day buffer
   around {breach_date} ({days_to_breach} days out). {client_name} has a
   {late_probability_pct}% modeled chance of paying {predicted_late_days}
   days late, which is a large driver of this. Consider: sending a payment
   reminder, or offering a small early-payment discount."

TASK: Reword the base template above in a warmer, more conversational tone
for a busy café owner. Keep every locked fact unchanged.
```

**LLM output (passes guardrail):**

> "Heads up — your cash cushion looks a little thin around **August 5th** (about **18 days** from now), mostly because **Northside Bistro** has a **92%** modeled chance of paying **2 weeks late** again. Our models suggest this is a lower-likelihood (~10%) scenario, not a certainty — but worth watching.
> - Send Northside Bistro a friendly payment reminder
> - Or offer them a small discount for paying early"

**Guardrail validator log for this tip:**

```json
{
  "tip_id": "tip_998231",
  "tenant_id": "biz_00842",
  "trigger_type": "deficit_warning",
  "guardrail_result": "PASS",
  "checks": {
    "numbers_match_source": true,
    "dates_match_source": true,
    "entity_names_match_source": true,
    "directive_language_detected": false
  },
  "served_text": "llm_phrased",
  "latency_ms": 340
}
```

**Example of a guardrail FAILURE (illustrative)** — the LLM slightly rounds a number, so the deterministic fallback is served instead of the LLM's version:

```json
{
  "tip_id": "tip_998255",
  "tenant_id": "biz_00913",
  "trigger_type": "receivable_latency",
  "guardrail_result": "FAIL",
  "checks": {
    "numbers_match_source": false,
    "detail": "LLM output contained '$3,000' but locked fact was invoice_amount=3182.40"
  },
  "served_text": "canonical_template_fallback",
  "action_taken": "reverted to rules-engine template; incident logged for prompt review"
}
```

---

## 5. SageMaker Model Registry — backtest promotion gate (Section 1, step 4)

```
Candidate model: global_lightgbm_quantile_v15
Challenger vs. current production (v14) and baseline (seasonal-naive)

┌──────────┬─────────────┬───────────────┬──────────────┬──────────┐
│ Horizon  │ WAPE (v15)  │ WAPE (v14)    │ Seasonal-naive│ Decision │
├──────────┼─────────────┼───────────────┼──────────────┼──────────┤
│ 7d       │ 0.017       │ 0.019         │ 0.045         │ ✅ PASS  │
│ 28d      │ 0.036       │ 0.038         │ 0.051         │ ✅ PASS  │
│ 91d      │ 0.098       │ 0.095         │ 0.124         │ ⚠️ HOLD  │
└──────────┴─────────────┴───────────────┴──────────────┴──────────┘

Gate rule: candidate must beat both production AND baseline on every
horizon to auto-promote. 91d regressed vs. v14 (0.098 > 0.095) — held
for manual review, v14 stays in production for the 91d horizon only.
```

---

## 6. SageMaker Model Monitor — data & prediction drift (Section 1, step 6)

```
Monitor: global_lightgbm_quantile_v14 — daily drift check
Run: 2026-07-19T03:00:00Z

┌────────────────────────────┬───────────┬───────────┬─────────────┬─────────┐
│ Feature                    │ Baseline  │ Current   │ Drift score │ Status  │
├────────────────────────────┼───────────┼───────────┼─────────────┼─────────┤
│ net_cashflow_roll_mean_28  │ 1,204.50  │ 1,198.10  │ 0.02        │ OK      │
│ outflow_roll_mean_90       │ 8,340.20  │ 9,910.75  │ 0.31        │ ⚠️ WARN │
│ business_age_days          │ 512.4     │ 498.9     │ 0.01        │ OK      │
│ industry (categorical)     │ n/a       │ n/a       │ PSI 0.06    │ OK      │
└────────────────────────────┴───────────┴───────────┴─────────────┴─────────┘

Alert: outflow_roll_mean_90 drift score 0.31 exceeds 0.25 threshold —
likely seasonal (summer supply-cost increase across food_service tenants).
Action: flagged for review, not auto-retrain (single-feature, explainable drift).
```

---

## 7. SageMaker Clarify — segment-level fairness report (Section 1, step 6)

```
Segment-level shortfall-alert quality — 91-day horizon
Run: 2026-07-19

┌───────────────────────┬───────────┬────────┬──────────────────┐
│ Segment                │ Precision │ Recall │ n (tenants)      │
├───────────────────────┼───────────┼────────┼──────────────────┤
│ Established (>1yr)     │ 0.93      │ 0.99   │ 2,140            │
│ New (<90 days)          │ 0.84      │ 0.91   │   310            │
│ Industry: food_service  │ 0.90      │ 0.97   │   410            │
│ Industry: trades/constr.│ 0.91      │ 0.98   │   380            │
│ Industry: retail        │ 0.89      │ 0.96   │   520            │
└───────────────────────┴───────────┴────────┴──────────────────┘

Flag: "New (<90 days)" segment trails established businesses by
9 points precision / 8 points recall — expected (cold-start, foundation
model handles this segment) but tracked explicitly so the gap doesn't
widen silently as tenant count grows.
```

---

## 8. CloudWatch — pipeline health dashboard (Section 1, step 6)

```
Dashboard: cashflow-coaching-prod

┌────────────────────────────────────┬─────────────┬──────────┐
│ Metric                             │ Last 24h    │ Status   │
├────────────────────────────────────┼─────────────┼──────────┤
│ Batch scoring job success rate     │ 100%        │ ✅       │
│ Batch scoring job duration (p95)   │ 34 min      │ ✅       │
│ Tip engine Lambda error rate       │ 0.02%       │ ✅       │
│ Tip engine Lambda p99 latency      │ 480 ms      │ ✅       │
│ LLM phrasing guardrail pass rate   │ 98.6%       │ ✅       │
│ LLM phrasing guardrail fail rate   │ 1.4%        │ ⚠️ watch │
│ API Gateway 5xx rate               │ 0.01%       │ ✅       │
│ DynamoDB throttled requests        │ 0           │ ✅       │
└────────────────────────────────────┴─────────────┴──────────┘

Alarm config: guardrail fail rate > 3% (rolling 1h) pages on-call —
current 1.4% is within normal range but trending up week-over-week,
flagged for the fortnightly tip-quality review.
```

---

## 9. QuickSight — business-facing analytics dashboard (Section 1, step 6)

```
Dashboard: Cash-Flow Coaching — Portfolio Overview (weekly refresh)

  Tenants onboarded ......................... 2,940   (+85 this week)
  % tenants "Healthy" ........................ 71%
  % tenants "Watch" .......................... 22%
  % tenants "At Risk" ......................... 7%
  Avg. forecast WAPE (91d, portfolio) ....... 0.098
  Tips shown this week ..................... 18,412
  Tip "was this helpful?" — Yes ............. 79%
  Tip "was this helpful?" — No ............... 9%
  Tip "was this helpful?" — No response ..... 12%
  Overdrafts avoided (est., self-reported) ... 34 businesses

  Top coaching tip categories this week:
    1. Receivable latency reminder ......... 41%
    2. Deficit / buffer warning ............ 27%
    3. Surplus opportunity ................. 19%
    4. Expense-creep flag .................. 13%
```

---

## 10. Model card (sample — Section 5, documentation)

```
Model card: global_lightgbm_quantile_v14
─────────────────────────────────────────
Intended use:   91-day-max cash-flow forecasting for SMB coaching tips.
                NOT for underwriting, credit decisions, or standalone
                financial advice.
Training data:  Curated S3 zone, 2,940 tenants, 18 months trailing
                window, PII-tokenized. Excludes tenants <14 days history
                (routed to foundation-model tier instead).
Metrics:        7d WAPE 0.019 | 28d WAPE 0.038 | 91d WAPE 0.098
                (vs. seasonal-naive 0.045 / 0.051 / 0.124)
Known limits:   Under-performs on <90-day-history tenants (handled by
                Chronos/AutoGluon tier instead); accuracy degrades for
                businesses with irregular/seasonal revenue not seen
                in training window.
Fairness notes: 8–9pt gap in precision/recall for new vs. established
                businesses (see Clarify report above) — monitored,
                not yet closed.
Owner:          ML Engineering — reviewed fortnightly with advisor panel.
```

---

## 11. User feedback loop — raw event sample (Section 1, step 6)

```json
[
  { "tip_id": "tip_998231", "tenant_id": "biz_00842", "feedback": "helpful", "ts": "2026-07-19T14:02:11Z" },
  { "tip_id": "tip_991204", "tenant_id": "biz_00611", "feedback": "not_helpful", "reason": "already_knew", "ts": "2026-07-19T09:14:55Z" },
  { "tip_id": "tip_990877", "tenant_id": "biz_00304", "feedback": "helpful", "ts": "2026-07-18T18:40:02Z" }
]
```
*Feeds back into the curated S3 zone and the fortnightly advisor tip-quality review.*
