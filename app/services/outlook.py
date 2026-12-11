"""Rule-based hiring outlook scoring from demand-side posting signals (no LLM).

LIMITATION: HiringOutlook is a DEMAND-SIDE PROXY computed strictly from Adzuna job posting
signals (volume, employer breadth, recency share, salary dispersion, and pay disclosure rate).
No candidate-supply, applicant-volume, or time-to-fill data is available.
"""

from __future__ import annotations

from typing import Any, Literal

from app.config import MIN_POSTINGS

OutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]


def compute_hiring_outlook(
    analysis: dict[str, Any],
    *,
    min_postings: int = MIN_POSTINGS,
) -> dict[str, Any]:
    """Deterministically score hiring outlook from demand, employer, recency, and salary signals."""
    demand = analysis.get("demand") or {}
    recency = demand.get("recency") or {}
    comp = analysis.get("compensation") or {}
    skills = (analysis.get("skills") or {}).get("skills") or []

    relevant_count = int(demand.get("relevant_count") or 0)
    employer_breadth = int(
        demand.get("unique_employer_count") or len(demand.get("top_employers") or [])
    )
    within_14 = int(recency.get("within_14_days") or 0)
    median_age = recency.get("median_age_days")
    recency_share = (within_14 / relevant_count) if relevant_count > 0 else 0.0

    n_disclosed = int(comp.get("n_disclosed") or 0)
    pay_disclosure_rate = (n_disclosed / relevant_count) if relevant_count > 0 else 0.0
    q1 = comp.get("q1")
    q3 = comp.get("q3")
    salary_dispersion = (
        round(float(q3) / float(q1), 2)
        if (n_disclosed >= 5 and q1 is not None and q3 is not None and float(q1) > 0)
        else None
    )

    top_skill_share = (
        (float(skills[0]["count"]) / relevant_count)
        if (skills and relevant_count > 0)
        else 0.0
    )

    signals = {
        "demand_volume": relevant_count,
        "employer_breadth": employer_breadth,
        "recency_share": round(recency_share, 3),
        "salary_dispersion": salary_dispersion,
        "pay_disclosure_rate": round(pay_disclosure_rate, 3),
        "median_age_days": median_age,
        "top_skill_share": round(top_skill_share, 3),
    }

    disp_str = f"Q3/Q1={salary_dispersion:.2f}" if salary_dispersion is not None else "Q3/Q1=n/a"
    recency_pct = round(recency_share * 100.0, 1)
    disc_pct = round(pay_disclosure_rate * 100.0, 1)

    if relevant_count == 0:
        rating: OutlookRating = "Hard to fill"
        reason = (
            "0 relevant postings found after search broadening, indicating a highly scarce "
            "or specialized niche (demand-side proxy; no candidate supply data)."
        )
    elif relevant_count < 10 or (
        relevant_count < min_postings and median_age is not None and float(median_age) >= 20.0
    ):
        rating = "Hard to fill"
        age_note = f"median age {median_age}d" if median_age is not None else "thin volume"
        reason = (
            f"Scarce supply of {relevant_count} relevant postings across {employer_breadth} employers "
            f"({age_note}, {recency_pct}% <=14d) points to Hard to fill (demand-side proxy)."
        )
    elif (
        relevant_count >= 50
        and employer_breadth >= 10
        and recency_share >= 0.65
        and ((salary_dispersion is not None and salary_dispersion >= 1.6) or top_skill_share >= 0.60)
    ):
        rating = "Hard to fill"
        reason = (
            f"High demand pressure ({relevant_count} postings, {employer_breadth} employers, "
            f"{recency_pct}% <=14d, {disp_str}) signals Hard to fill (demand-side proxy)."
        )
    elif (
        relevant_count >= min_postings
        and recency_share < 0.45
        and (salary_dispersion is None or salary_dispersion < 1.35)
    ):
        rating = "Favourable"
        reason = (
            f"Ample volume ({relevant_count} postings across {employer_breadth} employers) with "
            f"low recency pressure ({recency_pct}% <=14d, {disp_str}) indicates Favourable conditions "
            f"(demand-side proxy)."
        )
    else:
        rating = "Competitive"
        reason = (
            f"{relevant_count} postings across {employer_breadth} employers ({recency_pct}% <=14d, "
            f"{disp_str}, {disc_pct}% pay disclosed) indicate a Competitive market (demand-side proxy)."
        )

    return {
        "rating": rating,
        "reason": reason,
        "signals": signals,
        "limitation": "Demand-side proxy only; no candidate-supply or application-volume data available.",
    }
