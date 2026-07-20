<!-- markdownlint-disable MD025 MD033 -->
# Slide Deck — Cash-Flow Coaching Feature

*This is the actual slide content the speech (`02_presentation_speech.md`) points to. Each `---` is a new slide.
**Main slides 1–3 are the case-study deliverable (kept to the "max 2–3 slides" limit).** Slides marked
**BACKUP** are deliberately not part of that count — they're what you flip to if the trade-offs/Q&A portion of
the session goes deep on a specific topic. Paste into PowerPoint/Google Slides, or render as-is with
[Marp](https://marp.app/) / `reveal-md` — the frontmatter below is optional Marp config and is harmless if unused.*

```yaml
marp: true
paginate: true
```

---

## MAIN SLIDE 1 — Architecture & Assumptions

**Assumptions:** ships inside an existing SMB product with data connections already in place · 13-week rolling forecast horizon · thousands (not millions) of tenants at launch · coaching guidance, not licensed financial advice.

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
        E4["SageMaker Pipelines + Model Registry"]
        D1 --> D2
        D2 --> E1 --> E4
        D2 --> E2 --> E4
        D2 --> E3 --> E4
    end

    subgraph S3["5. Serving"]
        F1["Batch scoring - SageMaker Batch Transform"]
        F2[("Forecast store - DynamoDB")]
        F3["Coaching tip engine - Lambda"]
        F4["API Gateway"]
        F5["Mobile/web app"]
        F1 --> F2 --> F3 --> F4 --> F5
    end

    subgraph S4["6. Monitoring & Feedback"]
        G1["Model Monitor + Clarify"]
        G2["CloudWatch + QuickSight"]
    end

    C2 --> D1
    E4 --> F1
    F5 --> G3["User feedback"] --> C2
    D2 -.-> G1
    E4 -.-> G1
    F1 -.-> G2
    G1 -.-> G2
```

**Six stages:** Ingest (batch + streaming) → Preprocess (clean, tokenize PII) → Feature Store (offline + online) → Forecast (3-tier models) → Serve (batch compute, real-time tips) → Monitor (drift, segment fairness, feedback loop).

*Backed by a working prototype, not just this diagram — real backtested metrics throughout (`prototype/outputs/metrics_summary.md`).*

---

## MAIN SLIDE 2 — Design Rationale: Data, Models & Technical Choices

**Three-tier forecasting strategy, not one model:**
- Seasonal-naive / ETS baseline — day-one coverage, sets the bar every other model must beat
- Global LightGBM quantile model (P10/P50/P90), trained across the whole portfolio — transfers patterns to new tenants, ops-friendly (few models, not thousands)
- Pretrained foundation model (Amazon Chronos / AutoGluon-TimeSeries) — covers cold-start businesses the other two can't yet

**Why probabilistic, not a point forecast:** the question is *risk* ("could you run short?"), not a best guess — intervals are conformal-calibrated so "80% range" actually means ~80%.

**Model the change, not the level:** forecast the bounded net-cash-flow delta and add back the current balance — trees learn this far more reliably than "big number + small correction."

**Practical rigor, not just off-the-shelf defaults:** quantile-crossing fix (sort + enforce monotonicity) · conformal calibration (CQR, Romano et al. 2019) · native categorical handling · time-based walk-forward backtesting.

| Layer | Choice | Prototype-fast **and** production-scalable because… |
|---|---|---|
| Experimentation | SageMaker Studio + open-source (StatsForecast, LightGBM, AutoGluon) | Same libraries run inside the production pipeline — no rewrite |
| Serving | Batch forecast (nightly) + real-time Lambda tip engine | Decouples "cheap, infrequent" from "must react now" |
| Infra | Terraform/CDK, Feature Store, multi-tenant KMS isolation from day one | Prototype infra *is* production infra, just scaled up |

---

## MAIN SLIDE 3 — Delivery, Communication & Collaboration

**User delivery:** traffic-light headline (Healthy/Watch/At Risk) → progressive disclosure to 13-week chart · plain-language, action-oriented tips with a stated "why" · mobile-first · push/email for urgent risk · always labeled "guidance, not licensed financial advice."

**Documentation:** ADRs for technical decisions · model cards (data, use, limitations) · one-page value & risk brief for non-technical stakeholders.

**Collaboration:** small cross-functional pod (ML engineer, data engineer, PM, advisor SME **from week one**) · shadow mode → advisor-reviewed beta → gated rollout · decision rights: ML owns statistical validity, advisors own "actionable," product arbitrates.

**Top risks (plain English):** cold-start businesses get less reliable forecasts (labeled clearly) · quality capped by how much data is actually connected · sits near a financial-advice regulatory line (ongoing legal review) · sensitive data → breach is severe · must monitor fairness by business segment, not just on average.

**What we'd deliberately not do (yet):** custom deep learning from scratch · free-form LLM authoring of financial claims · real-time retraining/inference · ship without advisor + compliance review · roll out to 100% at once.

---

## BACKUP B1 — Phased Roadmap

- **Phase 1:** 1–2 integrations, baseline + global model, batch scoring, rule-based tips, shadow mode with a small advisor panel
- **Phase 2:** add foundation model for cold-start, feature store + full monitoring at scale, A/B test tip wording/thresholds
- **Phase 3:** deeper segmentation, tighter calibration, optional grounded-LLM tip phrasing
- **Gates are evidence-based, not calendar-based:** advance only once the prior phase's panel/metric bar is cleared
- **Rollout is feature-flagged per cohort:** once an advisor signs off a cohort, enabling it is a config change (hours), not a new release (quarters) — pipeline automation is what makes "phased" fast instead of slow

---

## BACKUP B2 — Evaluation Literacy Deep-Dive

- Direct multi-horizon forecasts (7/28/91d) — not recursive — to avoid compounding error
- Statistical metrics: WAPE, pinball loss, 80% interval coverage (post conformal calibration)
- Business metric: shortfall-alert **precision/recall** (flag vs. actual "ever went negative") — the metric an advisor actually cares about
- Asymmetric cost: missed warning (real overdraft) vs. false alarm (alert fatigue) — tune threshold accordingly, a product + business call, not just modeling
- Evaluate **by segment** (new vs. established, industry, size) — an aggregate average can hide who's underserved

---

## BACKUP B3 — Risk Register (non-technical, full detail)

| Risk | Why it matters | Mitigation |
|---|---|---|
| Cold-start unreliability | New businesses have thin history | Label confidence clearly; foundation model fallback |
| Data completeness | Partial account linkage → incomplete picture | Track & surface connection coverage per tenant |
| Regulatory grey zone | Coaching could read as financial advice | Ongoing Legal review; explicit disclaimers |
| Data sensitivity | Financial data breach = severe impact | Per-tenant KMS, least-privilege IAM, tokenized PII |
| Segment fairness | Aggregate accuracy can hide uneven quality | Segment-level monitoring, not just portfolio average |
| Cost governance | Unwatched ML spend grows quietly | Batch-first, tiered models by default |
| Trust / alert fatigue | Too many or too few alerts both erode trust | Track "helpful?" feedback; tune thresholds deliberately |

---

## BACKUP B4 — Team & People Decisions (detail)

- **Staffing sequence:** start lean (1 ML engineer + 1 data engineer + fractional PM) → add a data scientist once usage justifies deeper modeling
- **Advisor SME embedded from week one** — domain trust is the product, not an afterthought
- **Decision rights:** ML owns statistical validity; advisors own wording/what's "actionable"; product arbitrates disagreement
- **Cadence:** weekly ML/engineering sync · fortnightly advisor tip-quality review · monthly roadmap check-in
- **Bus-factor mitigation:** pair a junior data scientist on the feature pipeline early
- **Incident handling:** a wrong/misleading tip gets an SRE-style blameless postmortem, tied back to monitoring

---

## BACKUP B5 — What We Would Not Do (full detail)

- Not a custom deep-learning architecture from scratch on day one — baseline + global model + existing foundation model covers it for far less effort
- Not free-form LLM generation of the underlying financial claim — template/rules-grounded; an LLM may only *phrase* later
- Not real-time retraining or per-request inference for the forecast — solves a latency problem that doesn't exist
- Not shipping without business-advisor review **and** compliance sign-off — explicitly not an ML-only decision
- Not a 100%-at-once rollout — phased, advisor-reviewed, Product-owned pacing
- Not ML unilaterally picking which bank/accounting integrations come first — a Product/BD prioritization call
