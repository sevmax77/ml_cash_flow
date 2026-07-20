# Cash-Flow Coaching Feature — ML System Design Document

**Author:** ML Engineering candidate response | **Scope:** Case-study design doc (2–3 pages) | **Status:** Proposal, assumptions stated below

## Assumptions

- The feature ships **inside an existing SMB accounting/banking product** that already has (or is actively building) data connections — e.g. open banking (Plaid-style) and one major accounting API (Xero/QuickBooks). We are not building account connectivity from scratch.
- Forecast horizon = a rolling **13-week (91-day) cash flow view** (daily granularity for the first 14 days, weekly beyond), matching how SMB owners/advisors already plan.
- Initial scale is **thousands, not millions, of tenants** — informs a "prototype fast, scale the same code" strategy rather than a big-data-first build.
- The coaching tips are **guidance, not licensed financial advice** — Legal/Compliance sign-off is an assumed dependency, not an ML decision.
- Cloud platform = **AWS** (per role scope); patterns generalize to other clouds.
- This isn't a whiteboard-only design — a **working prototype ships alongside it** (`prototype/`): synthetic multi-tenant data, trained baseline + global LightGBM quantile models, conformal calibration, backtested evaluation, and a rules-based coaching engine. The metrics quoted throughout (WAPE, interval coverage, shortfall precision/recall) are real numbers from that run, not illustrative guesses — see `prototype/outputs/metrics_summary.md`.

## 1. Architecture — end-to-end ML pipeline

```mermaid
flowchart TD
    subgraph S1["1-2. Ingestion & Preprocessing"]
        A1["Bank feeds & accounting APIs"] --> B1["EventBridge/AppFlow + Kinesis"]
        B1 --> B3[("Raw zone - S3")]
        B3 --> C1["Glue ETL: clean, categorize, tokenize PII"]
        C1 --> C2[("Curated zone - S3 + Glue Catalog")]
    end

    subgraph S2["3-4. Features & Forecasting"]
        D1["Feature engineering<br/>Glue/SageMaker Processing"]
        D2[("SageMaker Feature Store")]
        E1["Baseline: seasonal-naive/ETS"]
        E2["Global LightGBM quantile model"]
        E3["Foundation model: Chronos/AutoGluon-TS"]
        E5["Receivables-latency model<br/>DeepAR/survival: per-client payment timing"]
        H1["Deterministic heuristics<br/>payroll/tax/rent - calendar rules, no ML"]
        E4["SageMaker Pipelines + Model Registry"]
        D1 --> D2
        D2 --> E1 --> E4
        D2 --> E2 --> E4
        D2 --> E3 --> E4
        D2 --> E5 --> E4
    end

    subgraph S3["5. Serving"]
        F1["Batch scoring - SageMaker Batch Transform"]
        F2[("Forecast store - DynamoDB")]
        F3["Coaching tip engine - Lambda<br/>rules select template + fill number/entity slots"]
        F3b["LLM phrasing - Lambda/Bedrock<br/>constrained rewrite: tone/wording only"]
        F3c{"Guardrail check<br/>facts match source?"}
        F4["API Gateway"]
        F5["Mobile/web app"]
        F1 --> F2 --> F3 --> F3b --> F3c
        F3c -->|pass| F4
        F3c -.->|fail: fallback to canonical template| F4
        F4 --> F5
    end

    subgraph S4["6. Monitoring & Feedback"]
        G1["Model Monitor + Clarify"]
        G2["CloudWatch + QuickSight"]
        G4["Guardrail pass/fail rate"]
    end

    C2 --> D1
    E4 --> F1
    F5 --> G3["User feedback"] --> C2
    D2 -.-> G1
    E4 -.-> G1
    F1 -.-> G2
    G1 -.-> G2
    F3c -.-> G4 -.-> G2
    H1 --> F3
```

**Flow & rationale:**

1. **Ingestion** — scheduled batch pulls (EventBridge → AppFlow/Lambda) for bank/accounting data, plus a Kinesis stream for near-real-time transaction events, landing in an S3 "raw" zone. Two paths because forecast quality needs full history, but tip *relevance* benefits from reacting to today's transactions.
2. **Preprocessing** — Glue ETL dedupes, normalizes currency/merchant categories, and **tokenizes PII** before anything downstream touches it. Output is a curated, cataloged S3 zone (Glue Data Catalog) — the single source of truth for training *and* analytics.
3. **Feature engineering** — rolling cash-flow aggregates, calendar/seasonality, receivables/payables aging, and business metadata are computed once and stored in **SageMaker Feature Store** (offline for training, online for low-latency serving). This eliminates train/serve skew, the most common cause of "worked in the notebook, broke in prod."
4. **Training/forecasting — a three-tier cash-flow model strategy, plus two specialized, non-interchangeable components:**
   - **Seasonal-naive/ETS baseline** — near-zero cost, covers every business from day one, and is the bar every other model must beat.
   - **Global LightGBM quantile model** — one model trained across *all* tenants (not one-per-business), producing P10/P50/P90 forecasts. A global model transfers cross-business patterns to new tenants immediately and keeps operations to "a handful of models," not thousands.
   - **Pretrained forecasting foundation model** (Amazon Chronos / AutoGluon-TimeSeries, 2024) — used for cold-start businesses (<90 days history) where the global model hasn't seen enough of *that* business yet, and as a champion/challenger benchmark.
   - **Receivables-latency model** (DeepAR or a survival-analysis model) — a *separate* model answering a different question than aggregate cash flow: "when will *this specific client* actually pay?" Per-client payment latency is a distinct, lower-dimensional problem, and modeling it directly (rather than hoping the aggregate forecast implicitly captures it) is what powers concentration-risk and late-payer tips.
   - **Deterministic heuristics for fixed costs** — payroll, tax deadlines, rent, and other contractually fixed obligations are **not modeled with ML at all**; they're known calendar dates and amounts, hardcoded as rules. Spending a probabilistic model's capacity on a number that's already known with certainty just adds avoidable error.
   - All ML components register into **SageMaker Model Registry** via **SageMaker Pipelines**, gated by an automatic backtest before promotion; the fixed-cost heuristics are versioned config, not registered models, and feed the tip engine directly.
5. **Serving** — deliberately **decoupled**: forecast *computation* is batch/nightly (cheap, doesn't need sub-second freshness — a cash position doesn't change that fast), written to DynamoDB. The **coaching tip engine (Lambda)** never hands a model a raw time series — it first evaluates the forecast + diagnostics into a small set of **structured, named triggers** with exact, pre-calculated dollar figures and dates as typed fields, e.g. *Deficit Warning* (balance breaches the 30-day operating buffer in N days), *Concentration Risk* (>X% of next period's projected cash depends on one client/invoice), *Receivable Latency* (client flagged with a modeled probability of paying N days late), *Surplus Opportunity* (projected excess cash idle for N days). It then selects an advisor-approved template and fills every slot itself — the LLM never computes, extracts, or approximates these numbers. An **LLM phrasing step** (a Bedrock-hosted model, e.g. Claude or Llama on Bedrock — kept inside the same AWS/KMS trust boundary as the rest of tenant data, rather than an external third-party API, so sensitive financial fields never leave our compliance boundary) then rewords the *already-complete* sentence for tone/variety only, via constrained generation: every fact is a locked slot in the prompt, phrasing is instructed to stay hedged ("our models suggest," "forecasts show" — never "you must"), and the model is told to rephrase around the fixed facts, never introduce new ones. A **guardrail validator** (regex/entity-match against the tip engine's canonical output) checks the LLM's output before delivery; any mismatch is dropped and the original deterministic template is served instead, so an LLM failure degrades to "less varied wording," never to "wrong or hallucinated claim." Templates themselves are authored/approved by business advisors, not freely generated — see trade-offs in the presentation notes.
6. **Monitoring & feedback** — SageMaker Model Monitor + Clarify track data/prediction drift and *segment-level* fairness (new vs. established, by industry); CloudWatch/QuickSight give pipeline-health and forecast-accuracy dashboards, including the **LLM guardrail pass/fail rate** as a first-class quality metric (a rising failure rate signals prompt drift and should trigger review); in-app "was this helpful?" feedback flows back into the curated zone, closing the loop for retraining and tip-rule tuning.

## 2. Technical choices — rapid prototyping *and* scalability

| Layer | Choice | Why it's both fast to prototype *and* scalable |
|---|---|---|
| Experimentation | SageMaker Studio notebooks + open-source (StatsForecast, LightGBM, AutoGluon-TimeSeries) on a sampled tenant set | Validates signal in days; **identical libraries** run inside the production pipeline — no rewrite when we scale |
| Orchestration | SageMaker Pipelines + Step Functions | Same pipeline definition runs on a laptop-sized sample or the full portfolio; just change the input |
| Storage | S3 (raw/curated) + Glue Catalog | Schema-on-read lets us iterate on features fast; catalog gives governance for free as tenant count grows |
| Features | SageMaker Feature Store | Avoids the #1 scaling failure mode (train/serve skew) from day one instead of retrofitting it later |
| Infra | Terraform/CDK from day one | "Prototype" infrastructure isn't throwaway — same templates promote to production |
| Multi-tenancy | Per-tenant KMS keys / row-level isolation, built in from the first version | Financial data — retrofitting isolation later is far riskier than building it in now |

## 3. Data & model approach

Historical transactions are aggregated into daily net cash flow per business, then modeled at **three forecast horizons (7/28/91 days) directly** (not recursively) to avoid compounding one-step errors. We forecast the **change** in cash position (bounded, roughly stationary) and add it back to the current balance — tree-based models learn this far more reliably than forecasting the raw balance level directly. Output is **probabilistic (P10/P50/P90)**, not a single number, because the coaching use case is fundamentally about *risk* ("could you run short?"), and we calibrate the intervals (conformal calibration on held-out data) so "80% range" actually means ~80% in practice — a raw quantile model's intervals usually don't, and shipping uncalibrated ranges to a small-business owner as if they were reliable would be misleading.

A few implementation details that matter more than they look: quantiles are trained as independent LightGBM models and then **sorted per-row to enforce monotonicity** (a known failure mode called *quantile crossing*, where an independently-optimized P10 can end up above the P50 — trivial to fix, easy to miss); calibration uses **split-conformal / CQR** (Romano, Patterson & Candès, 2019) — a single scalar margin learned on a held-out calibration slice, not a heuristic widening; categorical features (industry, business type) are passed as **native LightGBM categoricals**, not one-hot-encoded, since gradient-boosted trees handle high-cardinality categoricals far more efficiently that way; and the global-model choice follows the now-standard **M5-competition-style approach** (one model, business-level features, trained across the whole panel) rather than one model per tenant. Backtesting always uses a **time-based (walk-forward) split**, never a random shuffle — a random split leaks future information into training for a time series and would silently overstate accuracy.

Key financial patterns — expense creep, receivables aging past terms, revenue concentration, seasonal dips — are surfaced via feature importance and simple diagnostics, and **rules on top of the forecast + diagnostics** (not the model directly) decide which coaching tip fires. This keeps every tip explainable and auditable: "why am I seeing this?" always has a concrete, inspectable answer. Where an LLM is used at all, it is scoped strictly to **rewording an already fact-complete, advisor-approved template** — never to computing, retrieving, or inferring the numbers/claims themselves — and a guardrail step verifies its output still matches the source template's facts exactly before anything reaches the user, with automatic fallback to the plain template on any mismatch.

Two categories are deliberately modeled *outside* the general cash-flow forecast rather than folded into it. **Client-level payment timing** — will *this specific client* pay on time — is a distinct, lower-dimensional problem from aggregate net cash flow, so it gets its own model (DeepAR or survival analysis over each client's historical payment latency) rather than being left for the aggregate model to implicitly infer; its output feeds the Concentration Risk and Receivable Latency triggers directly. **Fixed, contractually-known costs** — payroll, tax deadlines, rent — are **not modeled at all**; they're deterministic calendar rules, because forecasting something already known with certainty only adds noise and a false sense of the model "knowing" something it was simply told.

The LLM phrasing step gets the same experimental rigor as the forecasting models, not shipped on faith: prompt changes run against a versioned **offline golden set** (100+ trigger → expected-tip pairs covering edge cases — negative numbers, multiple triggers firing at once, adversarial phrasing attempts) before deploy, gated on guardrail-catch-rate and hallucination-rate thresholds — the same backtest-gate pattern as the forecasting models, just applied to a prompt instead of a `.pkl` file. If usage volume ever justifies it, the natural next step is distilling the prompt into a small fine-tuned/instruction-tuned model to cut cost and latency, evaluated against the identical golden set so the quality bar never moves.

## 4. User impact

- **Traffic-light headline** (Healthy / Watch / At Risk) for a 10-second glance, with progressive disclosure into a 13-week chart for owners who want detail — accessible to both a time-poor café owner and a numerate operations lead.
- **Plain-language, action-oriented tips** ("Follow up on invoice #123, 45 days overdue") with a stated "why" and an honest confidence caveat — never raw metrics or jargon.
- **Tips cover opportunity, not just risk** — alongside deficit warnings (e.g. "Cash cushion looks tight around Aug 5 — Client X typically pays late; send a reminder or offer a small early-payment discount"), idle-surplus nudges too (e.g. "You're on track for a surplus that would sit idle for 60 days — consider an interest-bearing sweep or an early vendor pre-payment discount"). Every tip is phrased as a hedged suggestion ("our models suggest…") never a directive ("you must…").
- **Push/email nudges** for urgent risk, since owners won't necessarily open the app before it's too late.
- Explicit **"guidance, not licensed financial advice"** framing throughout.

## 5. Documentation & communication strategy

- **ADRs (Architecture Decision Records)** for durable technical decisions, versioned with the code — the "why," not just the "what."
- **Model cards** per model (training data, intended use, known limitations) — readable by engineers *and* compliance reviewers.
- A single **one-page "value & risk brief"** for non-technical stakeholders that translates metrics into business outcomes ("fewer surprise overdrafts," not "WAPE improved 0.03") — see the presentation for the full non-technical risk framing.
- Cadence: async written updates for product/business stakeholders; deeper architecture/ADR reviews with engineering.

## 6. Collaboration approach

A small **cross-functional pod** — ML engineer, data engineer, backend engineer, PM, and a **business/financial-advisor SME embedded from week 1** (not bolted on later, since domain trust *is* the product). Iteration path: **shadow mode → advisor-reviewed limited beta → gated rollout**, with a fortnightly tip-quality review between data scientists and advisors. Decision rights are explicit: ML owns statistical validity, advisors own what counts as "actionable" and how it's worded, product arbitrates disagreements. Speed comes from automation, not from skipping steps: SageMaker Pipelines + CI/CD auto-deploy any model, rule, or prompt change the moment it clears its backtest/golden-set gate — often same-day. Rollout itself is **feature-flagged per tenant cohort**, so once an advisor signs off a cohort, turning it on is a config change measured in hours, not a new release measured in quarters; the fortnightly advisor review is a human-bandwidth-bound *quality* checkpoint, not a *deployment* bottleneck.
