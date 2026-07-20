"""Rule-based coaching-tip generation on top of forecast output.

Deliberately deterministic and template-grounded (NOT free-form LLM
generation of financial claims) so every tip is auditable and defensible to
a business advisor / compliance reviewer. An LLM (e.g. Amazon Bedrock) may
be used later purely to *phrase* the selected template more naturally, but
never to invent the underlying number or claim - see docs/01_design_document.md,
"what we would deliberately not do".
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CoachingTip:
    severity: str  # "healthy" | "watch" | "at_risk"
    headline: str
    explanation: str
    action: str
    is_early_estimate: bool = False


def generate_tip(row: dict) -> CoachingTip:
    is_cold_start = row.get("business_age_days", 999) < 90
    q10_28 = row["q10_h28"]
    q10_91 = row["q10_h91"]
    creep_ratio = row.get("expense_creep_ratio") or 1.0

    if q10_28 < 0:
        tip = CoachingTip(
            severity="at_risk",
            headline="Possible cash shortfall within 4 weeks",
            explanation=(
                "In a cautious (~10%-likelihood) scenario your balance could turn "
                "negative within about 4 weeks, based on your recent cash-flow trend."
            ),
            action="Consider following up on outstanding invoices or delaying non-essential purchases.",
            is_early_estimate=is_cold_start,
        )
    elif q10_91 < 0:
        tip = CoachingTip(
            severity="watch",
            headline="Longer-term cash cushion looks thin",
            explanation=(
                "Your near-term position looks fine, but a cautious scenario shows a "
                "possible shortfall within the next 13 weeks."
            ),
            action="Worth building a little buffer over the next month, e.g. trimming discretionary spend.",
            is_early_estimate=is_cold_start,
        )
    elif creep_ratio > 1.2:
        tip = CoachingTip(
            severity="watch",
            headline="Your expenses have been creeping up",
            explanation=(
                f"Spending over the last 4 weeks is running about {round((creep_ratio - 1) * 100)}% "
                "above your trailing 3-month average."
            ),
            action="A quick review of recent bills/subscriptions could free up some cushion.",
            is_early_estimate=is_cold_start,
        )
    else:
        tip = CoachingTip(
            severity="healthy",
            headline="Cash flow looks healthy",
            explanation="Your projected balance stays comfortably positive across our forecast horizon.",
            action="No action needed right now - keep an eye on any upcoming large payments.",
            is_early_estimate=is_cold_start,
        )
    return tip
